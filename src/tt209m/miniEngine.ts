/**
 * Clean-Room 2-Layer FP32 Miniature SmallTwoTower Simulator (`src/tt209m/miniEngine.ts`).
 *
 * Implements the complete dual-tower forward pass across all 4 core arm regimes
 * (`arm1_rope`, `arm2_nope`, `arm3_dilution`, `case_b`), `K=2 MBE` `prev_block_delta_c`
 * rollback + SHA-1 Cache Firewall, and Static / S2D2 / EDLM block samplers.
 *
 * Strictly zero DOM, zero WebGL, zero Node built-ins, zero `Math.random()`.
 */

import {
  applyInterleavedRope,
  assembleMbeSlotTable,
  buildDct2Basis,
  clipScalar,
  computeDctSlotTable,
  computeEdlmImportanceWeights,
  exactEntropyFp32,
  forwardCaseBCrossAttention,
  layerNormNoBias,
  linearNoBias,
  sampleCategoricalFp64,
  softmaxRowInPlace,
  softplusScalar,
  swigluMlp,
  type CaseBBridgeWeights,
} from './operators';
import { DeterministicPrng, sha1Hex, sha256Hex, utf8Bytes } from './prng';
import { TT209M_MINI_CONFIG, type Tt209mCoreArmId } from './types';

export interface MiniLayerWeights {
  readonly ln1Weight: Float32Array;
  readonly cAttnWeight: Float32Array; // [3 * dModel, dModel]
  readonly cProjWeight: Float32Array; // [dModel, dModel]
  readonly ln2Weight: Float32Array;
  readonly gateProjWeight: Float32Array; // [ffnHidden, dModel]
  readonly upProjWeight: Float32Array; // [ffnHidden, dModel]
  readonly downProjWeight: Float32Array; // [dModel, ffnHidden]
}

export interface MiniBackboneWeights {
  readonly wteWeight: Float32Array; // [vocabSize, dModel]
  readonly lnFWeight: Float32Array; // [dModel]
  readonly layers: readonly MiniLayerWeights[];
}

export interface MiniArmRegimeSpec {
  readonly armId: Tt209mCoreArmId;
  readonly towerAUseDilution: boolean;
  readonly towerAUseRope: boolean;
  readonly towerARopeTheta: number;
  readonly towerBUseRope: boolean;
  readonly towerBRopeTheta: number;
  readonly logitMode: 'unshifted' | 'option2c';
  readonly dilutionMode: 'd0' | 'd4';
  readonly slotMode: 'none' | 'dct_resid';
  readonly bridgeMode: 'none' | 'b2_r64_d4';
}

export interface MiniKvCacheLayer {
  readonly k: Float32Array; // [nHeads, seqLen, headDim]
  readonly v: Float32Array; // [nHeads, seqLen, headDim]
  readonly committed: Float32Array | null; // [nHeads, seqLen]
  readonly seqLen: number;
}

export interface MiniTwoTowerModel {
  readonly regime: MiniArmRegimeSpec;
  readonly towerA: MiniBackboneWeights;
  readonly towerB: MiniBackboneWeights;
  readonly dctSlot: {
    readonly nSlots: number;
    readonly phi: Float32Array;
    readonly wSlot: Float32Array;
    readonly delta: Float32Array;
    readonly eSlot: Float32Array;
  } | null;
  readonly d4UBeta: Float32Array | null; // [nLayers, nHeads]
  readonly d4UTau: Float32Array | null; // [nLayers, nHeads]
  readonly bridges: readonly CaseBBridgeWeights[] | null;
  readonly weightsDigestSha256: string;
}

export function getMiniRegimeSpec(armId: Tt209mCoreArmId): MiniArmRegimeSpec {
  switch (armId) {
    case 'arm1_rope':
      return {
        armId,
        towerAUseDilution: false,
        towerAUseRope: true,
        towerARopeTheta: 500000,
        towerBUseRope: true,
        towerBRopeTheta: 500000,
        logitMode: 'unshifted',
        dilutionMode: 'd0',
        slotMode: 'none',
        bridgeMode: 'none',
      };
    case 'arm2_nope':
      return {
        armId,
        towerAUseDilution: false,
        towerAUseRope: false,
        towerARopeTheta: 10000,
        towerBUseRope: false,
        towerBRopeTheta: 10000,
        logitMode: 'unshifted',
        dilutionMode: 'd0',
        slotMode: 'dct_resid',
        bridgeMode: 'none',
      };
    case 'arm3_dilution':
      return {
        armId,
        towerAUseDilution: true,
        towerAUseRope: false,
        towerARopeTheta: 10000,
        towerBUseRope: false,
        towerBRopeTheta: 10000,
        logitMode: 'option2c',
        dilutionMode: 'd4',
        slotMode: 'dct_resid',
        bridgeMode: 'none',
      };
    case 'case_b':
      return {
        armId,
        towerAUseDilution: true,
        towerAUseRope: false,
        towerARopeTheta: 10000,
        towerBUseRope: true,
        towerBRopeTheta: 500000,
        logitMode: 'unshifted',
        dilutionMode: 'd0',
        slotMode: 'dct_resid',
        bridgeMode: 'b2_r64_d4',
      };
  }
}

function makeNormalArray(
  rng: DeterministicPrng,
  len: number,
  mean: number,
  std: number,
): Float32Array {
  const arr = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    arr[i] = rng.nextNormal(mean, std);
  }
  return arr;
}

function makeBackboneWeights(rng: DeterministicPrng): MiniBackboneWeights {
  const { dModel, ffnHidden, vocabSize, nLayers } = TT209M_MINI_CONFIG;
  const wteScale = 0.35 / Math.sqrt(dModel);
  const projScale = 0.35 / Math.sqrt(dModel);
  const ffnDownScale = 0.35 / Math.sqrt(ffnHidden);

  const wteWeight = makeNormalArray(rng, vocabSize * dModel, 0, wteScale);
  const layers: MiniLayerWeights[] = [];
  for (let l = 0; l < nLayers; l++) {
    layers.push({
      ln1Weight: makeNormalArray(rng, dModel, 1.0, 0.05),
      cAttnWeight: makeNormalArray(rng, 3 * dModel * dModel, 0, projScale),
      cProjWeight: makeNormalArray(rng, dModel * dModel, 0, projScale),
      ln2Weight: makeNormalArray(rng, dModel, 1.0, 0.05),
      gateProjWeight: makeNormalArray(rng, ffnHidden * dModel, 0, projScale),
      upProjWeight: makeNormalArray(rng, ffnHidden * dModel, 0, projScale),
      downProjWeight: makeNormalArray(rng, dModel * ffnHidden, 0, ffnDownScale),
    });
  }
  const lnFWeight = makeNormalArray(rng, dModel, 1.0, 0.05);
  return { wteWeight, lnFWeight, layers };
}

export function flattenCanonicalTensors(
  model: Omit<MiniTwoTowerModel, 'weightsDigestSha256'>,
): { readonly key: string; readonly shape: readonly number[]; readonly data: Float32Array }[] {
  const { dModel, nHeads, headDim, ffnHidden, vocabSize, nLayers, bridgeRank } = TT209M_MINI_CONFIG;
  const items: { key: string; shape: readonly number[]; data: Float32Array }[] = [];

  const pushBackbone = (prefix: string, bb: MiniBackboneWeights) => {
    items.push({ key: `${prefix}.transformer.wte.weight`, shape: [vocabSize, dModel], data: bb.wteWeight });
    items.push({ key: `${prefix}.transformer.ln_f.weight`, shape: [dModel], data: bb.lnFWeight });
    for (let i = 0; i < nLayers; i++) {
      const l = bb.layers[i]!;
      items.push({ key: `${prefix}.transformer.h.${i}.ln_1.weight`, shape: [dModel], data: l.ln1Weight });
      items.push({ key: `${prefix}.transformer.h.${i}.attn.c_attn.weight`, shape: [3 * dModel, dModel], data: l.cAttnWeight });
      items.push({ key: `${prefix}.transformer.h.${i}.attn.c_proj.weight`, shape: [dModel, dModel], data: l.cProjWeight });
      items.push({ key: `${prefix}.transformer.h.${i}.ln_2.weight`, shape: [dModel], data: l.ln2Weight });
      items.push({ key: `${prefix}.transformer.h.${i}.mlp.gate_proj.weight`, shape: [ffnHidden, dModel], data: l.gateProjWeight });
      items.push({ key: `${prefix}.transformer.h.${i}.mlp.up_proj.weight`, shape: [ffnHidden, dModel], data: l.upProjWeight });
      items.push({ key: `${prefix}.transformer.h.${i}.mlp.down_proj.weight`, shape: [dModel, ffnHidden], data: l.downProjWeight });
    }
  };

  pushBackbone('tower_a', model.towerA);
  pushBackbone('tower_b', model.towerB);

  if (model.dctSlot) {
    items.push({ key: 'dct_slot.w_slot', shape: [model.dctSlot.nSlots, dModel], data: model.dctSlot.wSlot });
    items.push({ key: 'dct_slot.delta', shape: [model.dctSlot.nSlots, dModel], data: model.dctSlot.delta });
  }
  if (model.d4UBeta && model.d4UTau) {
    items.push({ key: 'd4_u_beta', shape: [nLayers, nHeads], data: model.d4UBeta });
    items.push({ key: 'd4_u_tau', shape: [nLayers, nHeads], data: model.d4UTau });
  }
  if (model.bridges) {
    for (let i = 0; i < model.bridges.length; i++) {
      const br = model.bridges[i]!;
      items.push({ key: `bridges.${i}.gamma_k`, shape: [1, nHeads, 1, headDim], data: br.gammaK });
      items.push({ key: `bridges.${i}.gamma_v`, shape: [1, nHeads, 1, headDim], data: br.gammaV });
      items.push({ key: `bridges.${i}.a_k`, shape: [dModel, bridgeRank], data: br.aK });
      items.push({ key: `bridges.${i}.b_k`, shape: [bridgeRank, dModel], data: br.bK });
      items.push({ key: `bridges.${i}.a_v`, shape: [dModel, bridgeRank], data: br.aV });
      items.push({ key: `bridges.${i}.b_v`, shape: [bridgeRank, dModel], data: br.bV });
      items.push({ key: `bridges.${i}.alpha`, shape: [1, nHeads, 1, 1], data: br.alpha });
      if (br.uDil && br.uTau) {
        items.push({ key: `bridges.${i}.u_dil`, shape: [nHeads, nHeads], data: br.uDil });
        items.push({ key: `bridges.${i}.u_tau`, shape: [nHeads], data: br.uTau });
      }
    }
  }

  items.sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
  return items;
}

function float32LittleEndianBytes(arr: Float32Array): Uint8Array {
  const out = new Uint8Array(arr.length * 4);
  const dv = new DataView(out.buffer);
  for (let i = 0; i < arr.length; i++) {
    dv.setFloat32(i * 4, arr[i]!, true);
  }
  return out;
}

export function computeCanonicalWeightsDigest(
  model: Omit<MiniTwoTowerModel, 'weightsDigestSha256'>,
): string {
  const chunks: Uint8Array[] = [utf8Bytes('TT209M-MINI-F32-V1\n')];
  for (const item of flattenCanonicalTensors(model)) {
    chunks.push(utf8Bytes(`${item.key}|${item.shape.join(',')}\n`));
    chunks.push(float32LittleEndianBytes(item.data));
  }
  return sha256Hex(chunks);
}

export function createMiniModelForArm(
  armId: Tt209mCoreArmId,
  seed = 20261204,
): MiniTwoTowerModel {
  const regime = getMiniRegimeSpec(armId);
  const armSeedOffset =
    armId === 'arm1_rope' ? 0 : armId === 'arm2_nope' ? 1 : armId === 'arm3_dilution' ? 2 : 3;
  const rng = new DeterministicPrng(seed + armSeedOffset * 101);
  const { dModel, nHeads, headDim, blockSize, nLayers, bridgeRank } = TT209M_MINI_CONFIG;

  const towerA = makeBackboneWeights(rng);
  const towerB = makeBackboneWeights(rng);

  let dctSlot: MiniTwoTowerModel['dctSlot'] = null;
  if (regime.slotMode === 'dct_resid') {
    const nSlots = blockSize + (regime.logitMode === 'option2c' ? 1 : 0);
    const phi = buildDct2Basis(nSlots);
    const wSlot = makeNormalArray(rng, nSlots * dModel, 0, 0.12);
    const delta = makeNormalArray(rng, nSlots * dModel, 0, 0.05);
    const eSlot = computeDctSlotTable(phi, wSlot, delta, nSlots, dModel);
    dctSlot = { nSlots, phi, wSlot, delta, eSlot };
  }

  let d4UBeta: Float32Array | null = null;
  let d4UTau: Float32Array | null = null;
  if (regime.dilutionMode === 'd4' && regime.bridgeMode === 'none') {
    d4UBeta = makeNormalArray(rng, nLayers * nHeads, 0.6, 0.25);
    d4UTau = makeNormalArray(rng, nLayers * nHeads, -2.5, 0.5);
  }

  let bridges: CaseBBridgeWeights[] | null = null;
  if (regime.bridgeMode === 'b2_r64_d4') {
    bridges = [];
    const stdA = 1 / Math.sqrt(dModel);
    const stdB = 1 / Math.sqrt(bridgeRank);
    for (let i = 0; i < nLayers; i++) {
      bridges.push({
        gammaK: makeNormalArray(rng, nHeads * headDim, 1.0, 0.05),
        gammaV: makeNormalArray(rng, nHeads * headDim, 1.0, 0.05),
        aK: makeNormalArray(rng, dModel * bridgeRank, 0, stdA),
        bK: makeNormalArray(rng, bridgeRank * dModel, 0, stdB),
        aV: makeNormalArray(rng, dModel * bridgeRank, 0, stdA),
        bV: makeNormalArray(rng, bridgeRank * dModel, 0, stdB),
        alpha: makeNormalArray(rng, nHeads, 0.35, 0.2),
        uDil: makeNormalArray(rng, nHeads * nHeads, -1.0, 0.3),
        uTau: makeNormalArray(rng, nHeads, -1.4, 0.3),
      });
    }
  }

  const base = {
    regime,
    towerA,
    towerB,
    dctSlot,
    d4UBeta,
    d4UTau,
    bridges,
  };
  return {
    ...base,
    weightsDigestSha256: computeCanonicalWeightsDigest(base),
  };
}

function checkTokens(ids: readonly number[], masked = false) {
  const { vReal, maskId } = TT209M_MINI_CONFIG;
  if (!ids.length || !ids.every(i => Number.isInteger(i) && i >= 0 && (i < vReal || (masked && i === maskId))))
    throw Error('Invalid mini token sequence');
}

function checkCache(cache: readonly MiniKvCacheLayer[], dilution: boolean) {
  const { nLayers, nHeads, headDim } = TT209M_MINI_CONFIG;
  const n = cache[0]?.seqLen;
  if (cache.length !== nLayers || !Number.isSafeInteger(n) || n <= 0 ||
      !cache.every(layer => layer.seqLen === n && layer.k.length === nHeads * n * headDim &&
        layer.v.length === layer.k.length &&
        (dilution ? layer.committed?.length === n * nHeads : layer.committed === null)))
    throw Error('Invalid mini cache shape');
}

function embedTokenIds(wte: Float32Array, ids: readonly number[], dModel: number): Float32Array {
  const out = new Float32Array(ids.length * dModel);
  for (let t = 0; t < ids.length; t++) {
    const id = ids[t]!;
    out.set(wte.subarray(id * dModel, (id + 1) * dModel), t * dModel);
  }
  return out;
}

function splitQkvHeads(
  qkvFlat: Float32Array, // [seqLen, 3 * dModel]
  seqLen: number,
  nHeads: number,
  headDim: number,
): { readonly q: Float32Array; readonly k: Float32Array; readonly v: Float32Array } {
  const dModel = nHeads * headDim;
  const q = new Float32Array(nHeads * seqLen * headDim);
  const k = new Float32Array(nHeads * seqLen * headDim);
  const v = new Float32Array(nHeads * seqLen * headDim);
  for (let t = 0; t < seqLen; t++) {
    const base = t * 3 * dModel;
    for (let h = 0; h < nHeads; h++) {
      const dstOff = (h * seqLen + t) * headDim;
      q.set(qkvFlat.subarray(base + h * headDim, base + (h + 1) * headDim), dstOff);
      k.set(
        qkvFlat.subarray(base + dModel + h * headDim, base + dModel + (h + 1) * headDim),
        dstOff,
      );
      v.set(
        qkvFlat.subarray(base + 2 * dModel + h * headDim, base + 2 * dModel + (h + 1) * headDim),
        dstOff,
      );
    }
  }
  return { q, k, v };
}

function mergeHeadsToFlat(
  yHeads: Float32Array, // [nHeads, seqLen, headDim]
  seqLen: number,
  nHeads: number,
  headDim: number,
): Float32Array {
  const dModel = nHeads * headDim;
  const out = new Float32Array(seqLen * dModel);
  for (let t = 0; t < seqLen; t++) {
    for (let h = 0; h < nHeads; h++) {
      const srcOff = (h * seqLen + t) * headDim;
      out.set(yHeads.subarray(srcOff, srcOff + headDim), t * dModel + h * headDim);
    }
  }
  return out;
}

function projectClampedLogits(
  hidden: Float32Array,
  wteWeight: Float32Array,
  seqLen: number,
): Float32Array {
  const { dModel, vocabSize, vReal } = TT209M_MINI_CONFIG;
  const logits = linearNoBias(hidden, wteWeight, seqLen, dModel, vocabSize);
  for (let t = 0; t < seqLen; t++) {
    const off = t * vocabSize;
    for (let v = vReal; v < vocabSize; v++) {
      logits[off + v] = -1e9;
    }
  }
  return logits;
}

export function computeCacheSha1(cache: readonly MiniKvCacheLayer[]): string {
  const chunks: Uint8Array[] = [];
  for (const l of cache) {
    if (l.committed) {
      chunks.push(float32LittleEndianBytes(l.committed));
    }
    chunks.push(float32LittleEndianBytes(l.k));
    chunks.push(float32LittleEndianBytes(l.v));
  }
  return sha1Hex(chunks);
}

export function towerAPrefillPrompt(
  model: MiniTwoTowerModel,
  promptIds: readonly number[],
): { readonly cache: MiniKvCacheLayer[]; readonly lastLogits: Float32Array } {
  const { dModel, nHeads, headDim, ffnHidden } = TT209M_MINI_CONFIG;
  checkTokens(promptIds);
  const seq = promptIds.length;
  const scale = 1.0 / Math.sqrt(headDim);
  const posIds = Array.from({ length: seq }, (_, i) => i);

  let x = embedTokenIds(model.towerA.wteWeight, promptIds, dModel);
  const cache: MiniKvCacheLayer[] = [];

  for (let li = 0; li < model.towerA.layers.length; li++) {
    const layer = model.towerA.layers[li]!;
    const ln1 = layerNormNoBias(x, layer.ln1Weight, seq, dModel);
    const qkv = linearNoBias(ln1, layer.cAttnWeight, seq, dModel, 3 * dModel);
    const split = splitQkvHeads(qkv, seq, nHeads, headDim);
    const q = model.regime.towerAUseRope
      ? applyInterleavedRope(split.q, 1, nHeads, seq, headDim, posIds, model.regime.towerARopeTheta)
      : split.q;
    const k = model.regime.towerAUseRope
      ? applyInterleavedRope(split.k, 1, nHeads, seq, headDim, posIds, model.regime.towerARopeTheta)
      : split.k;
    const v = split.v;

    const yHeads = new Float32Array(nHeads * seq * headDim);
    const committedTotal = model.regime.towerAUseDilution ? new Float32Array(nHeads * seq) : null;
    const scores = new Float32Array(seq);
    const pMat = new Float32Array(seq * seq);
    const share = new Float32Array(seq);

    for (let h = 0; h < nHeads; h++) {
      const hOff = h * seq * headDim;
      for (let qi = 0; qi < seq; qi++) {
        for (let kj = 0; kj < seq; kj++) {
          if (kj > qi) {
            scores[kj] = -1e9;
          } else {
            let dot = 0;
            for (let d = 0; d < headDim; d++) {
              dot += q[hOff + qi * headDim + d]! * k[hOff + kj * headDim + d]!;
            }
            scores[kj] = dot * scale;
          }
        }
        softmaxRowInPlace(scores, 0, pMat, qi * seq, seq);
      }

      if (model.regime.towerAUseDilution && committedTotal) {
        const cCol = new Float32Array(seq);
        for (let qi = 0; qi < seq; qi++) {
          let sSum = 0;
          for (let kj = 0; kj < seq; kj++) {
            const p = pMat[qi * seq + kj]!;
            const s = p / (cCol[kj]! + p + 1e-9);
            share[kj] = s;
            sSum += s;
            cCol[kj] = cCol[kj]! + p;
          }
          const inv = 1.0 / (sSum + 1e-9);
          for (let d = 0; d < headDim; d++) {
            let acc = 0;
            for (let kj = 0; kj < seq; kj++) {
              acc += share[kj]! * inv * v[hOff + kj * headDim + d]!;
            }
            yHeads[hOff + qi * headDim + d] = acc;
          }
        }
        committedTotal.set(cCol, h * seq);
      } else {
        for (let qi = 0; qi < seq; qi++) {
          for (let d = 0; d < headDim; d++) {
            let acc = 0;
            for (let kj = 0; kj < seq; kj++) {
              acc += pMat[qi * seq + kj]! * v[hOff + kj * headDim + d]!;
            }
            yHeads[hOff + qi * headDim + d] = acc;
          }
        }
      }
    }

    const attnMerged = linearNoBias(
      mergeHeadsToFlat(yHeads, seq, nHeads, headDim),
      layer.cProjWeight,
      seq,
      dModel,
      dModel,
    );
    for (let i = 0; i < x.length; i++) x[i] = x[i]! + attnMerged[i]!;
    const ln2 = layerNormNoBias(x, layer.ln2Weight, seq, dModel);
    const mlpOut = swigluMlp(
      ln2,
      layer.gateProjWeight,
      layer.upProjWeight,
      layer.downProjWeight,
      seq,
      dModel,
      ffnHidden,
    );
    for (let i = 0; i < x.length; i++) x[i] = x[i]! + mlpOut[i]!;

    cache.push({ k, v, committed: committedTotal, seqLen: seq });
  }

  const lnF = layerNormNoBias(x, model.towerA.lnFWeight, seq, dModel);
  const allLogits = projectClampedLogits(lnF, model.towerA.wteWeight, seq);
  const { vocabSize } = TT209M_MINI_CONFIG;
  return {
    cache,
    lastLogits: allLogits.subarray((seq - 1) * vocabSize, seq * vocabSize),
  };
}

export interface TowerAStepOutput {
  readonly logits: Float32Array; // [sLen, vocabSize]
  readonly kNew: readonly Float32Array[];
  readonly vNew: readonly Float32Array[];
  readonly deltaPref: readonly (Float32Array | null)[];
  readonly cNew: readonly (Float32Array | null)[];
}

export function towerAReadonlyStep(
  model: MiniTwoTowerModel,
  newIds: readonly number[],
  cacheA: readonly MiniKvCacheLayer[],
): TowerAStepOutput {
  const { dModel, nHeads, headDim, ffnHidden } = TT209M_MINI_CONFIG;
  checkTokens(newIds);
  checkCache(cacheA, model.regime.towerAUseDilution);
  const sLen = newIds.length;
  const pLen = cacheA[0]!.seqLen;
  const totalLen = pLen + sLen;
  const scale = 1.0 / Math.sqrt(headDim);
  const posIds = Array.from({ length: sLen }, (_, i) => pLen + i);

  let x = embedTokenIds(model.towerA.wteWeight, newIds, dModel);
  const kNew: Float32Array[] = [];
  const vNew: Float32Array[] = [];
  const deltaPref: (Float32Array | null)[] = [];
  const cNew: (Float32Array | null)[] = [];

  for (let li = 0; li < model.towerA.layers.length; li++) {
    const layer = model.towerA.layers[li]!;
    const cLayer = cacheA[li]!;
    const ln1 = layerNormNoBias(x, layer.ln1Weight, sLen, dModel);
    const qkv = linearNoBias(ln1, layer.cAttnWeight, sLen, dModel, 3 * dModel);
    const split = splitQkvHeads(qkv, sLen, nHeads, headDim);
    const qS = model.regime.towerAUseRope
      ? applyInterleavedRope(split.q, 1, nHeads, sLen, headDim, posIds, model.regime.towerARopeTheta)
      : split.q;
    const kS = model.regime.towerAUseRope
      ? applyInterleavedRope(split.k, 1, nHeads, sLen, headDim, posIds, model.regime.towerARopeTheta)
      : split.k;
    const vS = split.v;

    const kAll = new Float32Array(nHeads * totalLen * headDim);
    const vAll = new Float32Array(nHeads * totalLen * headDim);
    for (let h = 0; h < nHeads; h++) {
      const dstHead = h * totalLen * headDim;
      kAll.set(cLayer.k.subarray(h * pLen * headDim, (h + 1) * pLen * headDim), dstHead);
      kAll.set(kS.subarray(h * sLen * headDim, (h + 1) * sLen * headDim), dstHead + pLen * headDim);
      vAll.set(cLayer.v.subarray(h * pLen * headDim, (h + 1) * pLen * headDim), dstHead);
      vAll.set(vS.subarray(h * sLen * headDim, (h + 1) * sLen * headDim), dstHead + pLen * headDim);
    }

    const yHeads = new Float32Array(nHeads * sLen * headDim);
    const dPrefLayer = model.regime.towerAUseDilution ? new Float32Array(nHeads * pLen) : null;
    const cNewLayer = model.regime.towerAUseDilution ? new Float32Array(nHeads * sLen) : null;

    const scores = new Float32Array(totalLen);
    const pRow = new Float32Array(totalLen);
    const share = new Float32Array(totalLen);

    for (let h = 0; h < nHeads; h++) {
      const qOffBase = h * sLen * headDim;
      const kOffBase = h * totalLen * headDim;
      const cPrefAcc = new Float32Array(pLen);
      const cSufAcc = new Float32Array(sLen);

      for (let qi = 0; qi < sLen; qi++) {
        for (let kj = 0; kj < totalLen; kj++) {
          if (kj > pLen + qi) {
            scores[kj] = -1e9;
          } else {
            let dot = 0;
            for (let d = 0; d < headDim; d++) {
              dot += qS[qOffBase + qi * headDim + d]! * kAll[kOffBase + kj * headDim + d]!;
            }
            scores[kj] = dot * scale;
          }
        }
        softmaxRowInPlace(scores, 0, pRow, 0, totalLen);

        if (model.regime.towerAUseDilution && cLayer.committed && dPrefLayer && cNewLayer) {
          let sSum = 0;
          for (let kj = 0; kj < pLen; kj++) {
            const p = pRow[kj]!;
            const cBefore = cLayer.committed[h * pLen + kj]! + cPrefAcc[kj]!;
            const s = p / (cBefore + p + 1e-9);
            share[kj] = s;
            sSum += s;
            cPrefAcc[kj] = cPrefAcc[kj]! + p;
          }
          for (let kj = 0; kj < sLen; kj++) {
            const p = pRow[pLen + kj]!;
            const s = p / (cSufAcc[kj]! + p + 1e-9);
            share[pLen + kj] = s;
            sSum += s;
            cSufAcc[kj] = cSufAcc[kj]! + p;
          }
          const inv = 1.0 / (sSum + 1e-9);
          for (let d = 0; d < headDim; d++) {
            let acc = 0;
            for (let kj = 0; kj < totalLen; kj++) {
              acc += share[kj]! * inv * vAll[kOffBase + kj * headDim + d]!;
            }
            yHeads[qOffBase + qi * headDim + d] = acc;
          }
        } else {
          for (let d = 0; d < headDim; d++) {
            let acc = 0;
            for (let kj = 0; kj < totalLen; kj++) {
              acc += pRow[kj]! * vAll[kOffBase + kj * headDim + d]!;
            }
            yHeads[qOffBase + qi * headDim + d] = acc;
          }
        }
      }

      if (dPrefLayer && cNewLayer) {
        dPrefLayer.set(cPrefAcc, h * pLen);
        cNewLayer.set(cSufAcc, h * sLen);
      }
    }

    const attnMerged = linearNoBias(
      mergeHeadsToFlat(yHeads, sLen, nHeads, headDim),
      layer.cProjWeight,
      sLen,
      dModel,
      dModel,
    );
    for (let i = 0; i < x.length; i++) x[i] = x[i]! + attnMerged[i]!;
    const ln2 = layerNormNoBias(x, layer.ln2Weight, sLen, dModel);
    const mlpOut = swigluMlp(
      ln2,
      layer.gateProjWeight,
      layer.upProjWeight,
      layer.downProjWeight,
      sLen,
      dModel,
      ffnHidden,
    );
    for (let i = 0; i < x.length; i++) x[i] = x[i]! + mlpOut[i]!;

    kNew.push(kS);
    vNew.push(vS);
    deltaPref.push(dPrefLayer);
    cNew.push(cNewLayer);
  }

  const lnF = layerNormNoBias(x, model.towerA.lnFWeight, sLen, dModel);
  const logits = projectClampedLogits(lnF, model.towerA.wteWeight, sLen);
  return { logits, kNew, vNew, deltaPref, cNew };
}

export function towerACommitBlock(
  model: MiniTwoTowerModel,
  blockIds: readonly number[],
  cacheA: readonly MiniKvCacheLayer[],
): {
  readonly newCache: MiniKvCacheLayer[];
  readonly lastLogits: Float32Array;
  readonly deltas: readonly (Float32Array | null)[];
} {
  const stepOut = towerAReadonlyStep(model, blockIds, cacheA);
  const { nHeads, headDim, vocabSize } = TT209M_MINI_CONFIG;
  const sLen = blockIds.length;
  const pLen = cacheA[0]!.seqLen;
  const totalLen = pLen + sLen;

  const newCache: MiniKvCacheLayer[] = [];
  for (let li = 0; li < cacheA.length; li++) {
    const prev = cacheA[li]!;
    const kCat = new Float32Array(nHeads * totalLen * headDim);
    const vCat = new Float32Array(nHeads * totalLen * headDim);
    for (let h = 0; h < nHeads; h++) {
      const dstHead = h * totalLen * headDim;
      kCat.set(prev.k.subarray(h * pLen * headDim, (h + 1) * pLen * headDim), dstHead);
      kCat.set(
        stepOut.kNew[li]!.subarray(h * sLen * headDim, (h + 1) * sLen * headDim),
        dstHead + pLen * headDim,
      );
      vCat.set(prev.v.subarray(h * pLen * headDim, (h + 1) * pLen * headDim), dstHead);
      vCat.set(
        stepOut.vNew[li]!.subarray(h * sLen * headDim, (h + 1) * sLen * headDim),
        dstHead + pLen * headDim,
      );
    }

    let committedCat: Float32Array | null = null;
    const dp = stepOut.deltaPref[li];
    const cn = stepOut.cNew[li];
    if (prev.committed && dp && cn) {
      committedCat = new Float32Array(nHeads * totalLen);
      for (let h = 0; h < nHeads; h++) {
        const dstHead = h * totalLen;
        for (let j = 0; j < pLen; j++) {
          committedCat[dstHead + j] = prev.committed[h * pLen + j]! + dp[h * pLen + j]!;
        }
        committedCat.set(cn.subarray(h * sLen, (h + 1) * sLen), dstHead + pLen);
      }
    }
    newCache.push({ k: kCat, v: vCat, committed: committedCat, seqLen: totalLen });
  }

  return {
    newCache,
    lastLogits: stepOut.logits.subarray((sLen - 1) * vocabSize, sLen * vocabSize),
    deltas: stepOut.deltaPref,
  };
}

export function rollbackCacheBeforePrev(
  cacheAfterPrev: readonly MiniKvCacheLayer[],
  prevDeltaC: readonly (Float32Array | null)[],
  nPrevStart: number,
): MiniKvCacheLayer[] {
  const { nHeads, headDim } = TT209M_MINI_CONFIG;
  checkCache(cacheAfterPrev, !!cacheAfterPrev[0]?.committed);
  if (!Number.isSafeInteger(nPrevStart) || nPrevStart < 0 || nPrevStart > cacheAfterPrev[0].seqLen ||
      prevDeltaC.length !== cacheAfterPrev.length ||
      !cacheAfterPrev.every((layer, i) => layer.committed
        ? prevDeltaC[i]?.length === nHeads * nPrevStart : prevDeltaC[i] == null))
    throw Error('Invalid rollback boundary');
  return cacheAfterPrev.map((layer, li) => {
    const pLen = layer.seqLen;
    const kSlice = new Float32Array(nHeads * nPrevStart * headDim);
    const vSlice = new Float32Array(nHeads * nPrevStart * headDim);
    for (let h = 0; h < nHeads; h++) {
      kSlice.set(
        layer.k.subarray(h * pLen * headDim, h * pLen * headDim + nPrevStart * headDim),
        h * nPrevStart * headDim,
      );
      vSlice.set(
        layer.v.subarray(h * pLen * headDim, h * pLen * headDim + nPrevStart * headDim),
        h * nPrevStart * headDim,
      );
    }
    let committedSlice: Float32Array | null = null;
    if (layer.committed) {
      const dp = prevDeltaC[li];
      committedSlice = new Float32Array(nHeads * nPrevStart);
      for (let h = 0; h < nHeads; h++) {
        for (let j = 0; j < nPrevStart; j++) {
          committedSlice[h * nPrevStart + j] =
            layer.committed[h * pLen + j]! - (dp ? dp[h * nPrevStart + j]! : 0);
        }
      }
    }
    return { k: kSlice, v: vSlice, committed: committedSlice, seqLen: nPrevStart };
  });
}

export function prefillPromptForMiniModel(
  model: MiniTwoTowerModel,
  promptIds: readonly number[],
): {
  readonly cache: MiniKvCacheLayer[];
  readonly lastLogits: Float32Array;
  readonly anchorTok: number | null;
} {
  if (model.regime.logitMode === 'option2c') {
    const aIn = [TT209M_MINI_CONFIG.eotId, ...promptIds.slice(0, -1)];
    const { cache } = towerAPrefillPrompt(model, aIn);
    const anchorTok = promptIds[promptIds.length - 1]!;
    const step = towerAReadonlyStep(model, [anchorTok], cache);
    return { cache, lastLogits: step.logits.slice(0, TT209M_MINI_CONFIG.vocabSize), anchorTok };
  }
  const { cache, lastLogits } = towerAPrefillPrompt(model, promptIds);
  return { cache, lastLogits, anchorTok: null };
}

export function denoiseSingleBlock(
  model: MiniTwoTowerModel,
  blockIds: readonly number[],
  cacheA: readonly MiniKvCacheLayer[],
  opts: {
    readonly blockOffset: number;
    readonly blockSize?: number;
    readonly anchorTok?: number | null;
    readonly nopeZeroRightSlot?: boolean;
  },
): Float32Array {
  const { dModel, nHeads, headDim, ffnHidden, vocabSize, vReal } = TT209M_MINI_CONFIG;
  const blockSize = opts.blockSize ?? TT209M_MINI_CONFIG.blockSize;
  const nOut = blockIds.length;
  const hasAnchor = opts.anchorTok !== undefined && opts.anchorTok !== null;
  checkTokens(blockIds, true);
  checkCache(cacheA, model.regime.towerAUseDilution);
  if (hasAnchor) checkTokens([opts.anchorTok!]);
  if (hasAnchor !== (model.regime.logitMode === 'option2c') || opts.blockOffset !== cacheA[0].seqLen ||
      !Number.isSafeInteger(blockSize) || blockSize <= 0 || nOut > 2 * blockSize ||
      (model.dctSlot && blockSize + Number(hasAnchor) > model.dctSlot.nSlots))
    throw Error('Invalid mini block boundary');
  const bIds = hasAnchor ? [opts.anchorTok!, ...blockIds] : [...blockIds];
  const slotLen = bIds.length;

  let x = embedTokenIds(model.towerB.wteWeight, bIds, dModel);
  if (model.dctSlot) {
    const isOpt2c = model.regime.logitMode === 'option2c';
    let slotAdd: Float32Array;
    if (slotLen <= model.dctSlot.nSlots) {
      slotAdd = model.dctSlot.eSlot.subarray(0, slotLen * dModel);
    } else {
      slotAdd = assembleMbeSlotTable(
        model.dctSlot.eSlot,
        model.dctSlot.nSlots,
        blockSize,
        dModel,
        isOpt2c,
        Boolean(opts.nopeZeroRightSlot),
      );
    }
    for (let i = 0; i < x.length; i++) x[i] = x[i]! + slotAdd[i]!;
  }

  const posStart = model.regime.bridgeMode === 'b2_r64_d4' ? 0 : opts.blockOffset;
  const posIds = Array.from({ length: slotLen }, (_, i) => posStart + i);
  const pLen = cacheA[0]!.seqLen;
  const scale = 1.0 / Math.sqrt(headDim);

  for (let li = 0; li < model.towerB.layers.length; li++) {
    const layer = model.towerB.layers[li]!;
    const cLayer = cacheA[li]!;
    const ln1 = layerNormNoBias(x, layer.ln1Weight, slotLen, dModel);
    const qkv = linearNoBias(ln1, layer.cAttnWeight, slotLen, dModel, 3 * dModel);
    const split = splitQkvHeads(qkv, slotLen, nHeads, headDim);

    const qRot = model.regime.towerBUseRope
      ? applyInterleavedRope(split.q, 1, nHeads, slotLen, headDim, posIds, model.regime.towerBRopeTheta)
      : split.q;
    const kRot = model.regime.towerBUseRope
      ? applyInterleavedRope(split.k, 1, nHeads, slotLen, headDim, posIds, model.regime.towerBRopeTheta)
      : split.k;

    let yHeads: Float32Array;
    if (model.bridges) {
      // Case B split-softmax: y_self(q_rot, k_rot, v) + y_cross(q_unrot, k_pref, v_pref)
      yHeads = new Float32Array(nHeads * slotLen * headDim);
      const scores = new Float32Array(slotLen);
      const probs = new Float32Array(slotLen);
      for (let h = 0; h < nHeads; h++) {
        const hOff = h * slotLen * headDim;
        for (let qi = 0; qi < slotLen; qi++) {
          for (let kj = 0; kj < slotLen; kj++) {
            let dot = 0;
            for (let d = 0; d < headDim; d++) {
              dot += qRot[hOff + qi * headDim + d]! * kRot[hOff + kj * headDim + d]!;
            }
            scores[kj] = dot * scale;
          }
          softmaxRowInPlace(scores, 0, probs, 0, slotLen);
          for (let d = 0; d < headDim; d++) {
            let acc = 0;
            for (let kj = 0; kj < slotLen; kj++) {
              acc += probs[kj]! * split.v[hOff + kj * headDim + d]!;
            }
            yHeads[hOff + qi * headDim + d] = acc;
          }
        }
      }
      const cBlkSingle = cLayer.committed ? new Float32Array(cLayer.committed) : null;
      const yCross = forwardCaseBCrossAttention(
        split.q,
        cLayer.k,
        cLayer.v,
        model.bridges[li]!,
        null,
        1,
        nHeads,
        headDim,
        nHeads,
        headDim,
        slotLen,
        pLen,
        TT209M_MINI_CONFIG.bridgeRank,
        scale,
        cBlkSingle,
        slotLen,
      );
      for (let i = 0; i < yHeads.length; i++) {
        yHeads[i] = yHeads[i]! + yCross[i]!;
      }
    } else {
      const totalKeys = pLen + slotLen;
      yHeads = new Float32Array(nHeads * slotLen * headDim);
      const scores = new Float32Array(totalKeys);
      const probs = new Float32Array(totalKeys);

      for (let h = 0; h < nHeads; h++) {
        const qOffBase = h * slotLen * headDim;
        const kpOffBase = h * pLen * headDim;
        let d4Bias: Float32Array | null = null;
        if (model.regime.dilutionMode === 'd4' && cLayer.committed && model.d4UBeta && model.d4UTau) {
          const beta = softplusScalar(model.d4UBeta[li * nHeads + h]!);
          const invTau = Math.exp(-clipScalar(model.d4UTau[li * nHeads + h]!, -6.0, 6.0));
          d4Bias = new Float32Array(pLen);
          for (let j = 0; j < pLen; j++) {
            d4Bias[j] = -beta * Math.log1p(Math.max(cLayer.committed[h * pLen + j]!, 0) * invTau);
          }
        }

        for (let qi = 0; qi < slotLen; qi++) {
          for (let j = 0; j < pLen; j++) {
            let dot = 0;
            for (let d = 0; d < headDim; d++) {
              dot += qRot[qOffBase + qi * headDim + d]! * cLayer.k[kpOffBase + j * headDim + d]!;
            }
            scores[j] = dot * scale + (d4Bias ? d4Bias[j]! : 0);
          }
          for (let k = 0; k < slotLen; k++) {
            let dot = 0;
            for (let d = 0; d < headDim; d++) {
              dot += qRot[qOffBase + qi * headDim + d]! * kRot[qOffBase + k * headDim + d]!;
            }
            scores[pLen + k] = dot * scale;
          }
          softmaxRowInPlace(scores, 0, probs, 0, totalKeys);
          for (let d = 0; d < headDim; d++) {
            let acc = 0;
            for (let j = 0; j < pLen; j++) acc += probs[j]! * cLayer.v[kpOffBase + j * headDim + d]!;
            for (let k = 0; k < slotLen; k++) acc += probs[pLen + k]! * split.v[qOffBase + k * headDim + d]!;
            yHeads[qOffBase + qi * headDim + d] = acc;
          }
        }
      }
    }

    const attnMerged = linearNoBias(
      mergeHeadsToFlat(yHeads, slotLen, nHeads, headDim),
      layer.cProjWeight,
      slotLen,
      dModel,
      dModel,
    );
    for (let i = 0; i < x.length; i++) x[i] = x[i]! + attnMerged[i]!;
    const ln2 = layerNormNoBias(x, layer.ln2Weight, slotLen, dModel);
    const mlpOut = swigluMlp(
      ln2,
      layer.gateProjWeight,
      layer.upProjWeight,
      layer.downProjWeight,
      slotLen,
      dModel,
      ffnHidden,
    );
    for (let i = 0; i < x.length; i++) x[i] = x[i]! + mlpOut[i]!;
  }

  const lnF = layerNormNoBias(x, model.towerB.lnFWeight, slotLen, dModel);
  const fullLogits = projectClampedLogits(lnF, model.towerB.wteWeight, slotLen);
  const out = new Float32Array(nOut * vReal);
  for (let t = 0; t < nOut; t++) {
    out.set(fullLogits.subarray(t * vocabSize, t * vocabSize + vReal), t * vReal);
  }
  return out;
}

export interface MiniMbeRollbackCheckResult {
  readonly armId: Tt209mCoreArmId;
  readonly sha1Before: string;
  readonly sha1AfterReadonly: string;
  readonly firewallSha1Invariant: boolean;
  readonly maxKvErr: number;
  readonly maxCommittedErr: number;
  readonly naiveTruncationCommittedErr: number;
  readonly prevTokens: readonly number[];
  readonly currTokens: readonly number[];
}

export function runMiniMbeRollbackCheck(
  armId: Tt209mCoreArmId,
  seed = 20261204,
): MiniMbeRollbackCheckResult {
  return rollbackForMiniModel(createMiniModelForArm(armId, seed));
}

export function rollbackForMiniModel(model: MiniTwoTowerModel): MiniMbeRollbackCheckResult {
  const { armId } = model.regime;
  const { blockSize } = TT209M_MINI_CONFIG;
  const promptIds = [3, 11, 27, 42];
  const { cache: cacheBefore, anchorTok } = prefillPromptForMiniModel(model, promptIds);
  const sha1Before = computeCacheSha1(cacheBefore);
  towerAReadonlyStep(model, [5, 9, 14, 21], cacheBefore);
  const sha1AfterReadonly = computeCacheSha1(cacheBefore);

  const prevIds = anchorTok !== null ? [anchorTok, 5, 9, 14] : [5, 9, 14, 21];
  const currIds = [12, 18, 25, 31];
  const { newCache: cacheAfterPrev, deltas } = towerACommitBlock(model, prevIds, cacheBefore);
  const rolled = rollbackCacheBeforePrev(cacheAfterPrev, deltas, blockSize);

  let maxKvErr = 0;
  let maxCommittedErr = 0;
  let naiveTruncationCommittedErr = 0;

  for (let li = 0; li < cacheBefore.length; li++) {
    const before = cacheBefore[li]!;
    const r = rolled[li]!;
    const after = cacheAfterPrev[li]!;
    for (let i = 0; i < before.k.length; i++) {
      maxKvErr = Math.max(maxKvErr, Math.abs(r.k[i]! - before.k[i]!), Math.abs(r.v[i]! - before.v[i]!));
    }
    if (before.committed && r.committed && after.committed) {
      const { nHeads } = TT209M_MINI_CONFIG;
      for (let h = 0; h < nHeads; h++) {
        for (let j = 0; j < blockSize; j++) {
          const bVal = before.committed[h * blockSize + j]!;
          const rVal = r.committed[h * blockSize + j]!;
          const nVal = after.committed[h * after.seqLen + j]!;
          maxCommittedErr = Math.max(maxCommittedErr, Math.abs(rVal - bVal));
          naiveTruncationCommittedErr = Math.max(naiveTruncationCommittedErr, Math.abs(nVal - bVal));
        }
      }
    }
  }

  return {
    armId,
    sha1Before,
    sha1AfterReadonly,
    firewallSha1Invariant: sha1Before === sha1AfterReadonly,
    maxKvErr,
    maxCommittedErr,
    naiveTruncationCommittedErr,
    prevTokens: prevIds,
    currTokens: currIds,
  };
}

export interface MiniSamplerRunResult {
  readonly armId: Tt209mCoreArmId;
  readonly samplerKind: 'static_t16' | 's2d2_reject_only' | 'edlm_k8';
  readonly tokens: readonly number[];
  readonly nfe: number;
  readonly denoiseCalls?: number;
  readonly towerACalls?: number;
  readonly accepted: number;
  readonly rejected: number;
  readonly ess: number;
}

function logProbFp64(
  logitsRow: Float32Array,
  tokenId: number,
  vReal: number,
  temp: number,
): number {
  const tEff = temp <= 0 ? 1.0 : temp;
  let maxVal = -Infinity;
  for (let v = 0; v < vReal; v++) {
    const val = logitsRow[v]! / tEff;
    if (val > maxVal) maxVal = val;
  }
  let sumExp = 0;
  for (let v = 0; v < vReal; v++) {
    sumExp += Math.exp(logitsRow[v]! / tEff - maxVal);
  }
  return logitsRow[tokenId]! / tEff - maxVal - Math.log(sumExp);
}

export function runMiniSamplerBlock(
  armId: Tt209mCoreArmId,
  samplerKind: 'static_t16' | 's2d2_reject_only' | 'edlm_k8',
  seed = 7777,
  modelSeed = 20261204,
): MiniSamplerRunResult {
  if (!Number.isSafeInteger(seed) || !Number.isSafeInteger(modelSeed) ||
      !['static_t16', 's2d2_reject_only', 'edlm_k8'].includes(samplerKind)) throw Error('Invalid sampler config');
  const model = createMiniModelForArm(armId, modelSeed);
  const rng = new DeterministicPrng(seed);
  return sampleMiniWithDraws(model, samplerKind, () => rng.nextFloat64());
}

// A shared execution path for live seeds and external replay tapes. K4 is
// distinct from the UI K8 regime; callers cannot label a K4 result as K8.
export function sampleMiniWithDraws<K extends MiniSamplerRunResult['samplerKind'] | 'edlm_k4'>(
  model: MiniTwoTowerModel, samplerKind: K, next: () => number,
): Omit<MiniSamplerRunResult, 'samplerKind'> & { samplerKind: K; steps?: number; verifications?: number } {
  const { armId } = model.regime;
  const draw = () => {
    const u = next();
    if (!(u >= 0 && u < 1)) throw Error('Invalid or exhausted sampler tape');
    return u;
  };
  const { blockSize, maskId, vReal, vocabSize } = TT209M_MINI_CONFIG;
  const promptIds = [3, 11, 27, 42];
  const temp = 0.9;
  const { cache, lastLogits, anchorTok } = prefillPromptForMiniModel(model, promptIds);

  if (samplerKind === 'static_t16') {
    const xB = new Int32Array(blockSize).fill(maskId);
    let nfe = 0;
    for (let step = 0; step < blockSize; step++) {
      const mPos: number[] = [];
      for (let i = 0; i < blockSize; i++) if (xB[i] === maskId) mPos.push(i);
      if (mPos.length === 0) break;
      nfe += 1;
      const logits = denoiseSingleBlock(model, Array.from(xB), cache, {
        blockOffset: promptIds.length,
        blockSize,
        anchorTok,
      });
      const ent = exactEntropyFp32(logits, blockSize, vReal, temp, vReal);
      let bestPos = mPos[0]!;
      let bestH = ent[bestPos]!;
      for (const p of mPos) {
        if (ent[p]! < bestH) {
          bestH = ent[p]!;
          bestPos = p;
        }
      }
      const { tokens } = sampleCategoricalFp64(
        logits.subarray(bestPos * vReal, (bestPos + 1) * vReal),
        1,
        vReal,
        [draw()],
        temp,
        vReal,
      );
      xB[bestPos] = tokens[0]!;
    }
    return { armId, samplerKind, tokens: Array.from(xB), nfe, denoiseCalls: nfe, towerACalls: 0, accepted: blockSize, rejected: 0, ess: 1.0 };
  }

  if (samplerKind === 's2d2_reject_only') {
    const tauSpan = 2;
    const gamma = 0.9;
    const xB = new Int32Array(blockSize).fill(maskId);
    let nfe = 0;
    let steps = 0;
    let towerACalls = 0;
    let acceptedCount = 0;
    let rejectedCount = 0;
    for (let step = 0; step < blockSize; step++) {
      const mPos: number[] = [];
      for (let i = 0; i < blockSize; i++) if (xB[i] === maskId) mPos.push(i);
      if (mPos.length === 0) break;
      nfe += 1;
      const logits = denoiseSingleBlock(model, Array.from(xB), cache, {
        blockOffset: promptIds.length,
        blockSize,
        anchorTok,
      });
      steps++;
      const uDraws = mPos.map(() => draw());
      const mLogits = new Float32Array(mPos.length * vReal);
      for (let j = 0; j < mPos.length; j++) {
        mLogits.set(logits.subarray(mPos[j]! * vReal, (mPos[j]! + 1) * vReal), j * vReal);
      }
      const { tokens: hatM, probs: pM } = sampleCategoricalFp64(
        mLogits,
        mPos.length,
        vReal,
        uDraws,
        temp,
        vReal,
      );
      const hatX = xB.slice();
      const pFull = new Float32Array(blockSize);
      for (let j = 0; j < mPos.length; j++) {
        hatX[mPos[j]!] = hatM[j]!;
        pFull[mPos[j]!] = pM[j]!;
      }
      const a = mPos[0]!;
      let c = a;
      while (c + 1 < blockSize && xB[c + 1] === maskId) c++;
      const spanLen = c - a + 1;
      if (spanLen >= tauSpan) {
        nfe += 1;
        const tilde =
          anchorTok !== null
            ? [anchorTok, ...Array.from(xB.subarray(0, a)), ...Array.from(hatX.subarray(a, c))]
            : [...Array.from(xB.subarray(0, a)), ...Array.from(hatX.subarray(a, c))];
        const aLogits =
          tilde.length > 0 ? (towerACalls += 1, towerAReadonlyStep(model, tilde, cache).logits) : new Float32Array(0);
        const getVerRow = (k: number): Float32Array =>
          anchorTok !== null
            ? aLogits.subarray((a + k) * vocabSize, (a + k) * vocabSize + vReal)
            : a === 0 && k === 0
              ? lastLogits.subarray(0, vReal)
              : aLogits.subarray((a + k - 1) * vocabSize, (a + k - 1) * vocabSize + vReal);

        const accepted: [number, number][] = [];
        for (let k = 0; k < spanLen; k++) {
          const i = a + k;
          const verRow = getVerRow(k);
          const qSel = Math.fround(Math.exp(logProbFp64(verRow, hatX[i]!, vReal, temp)));
          const ratio = qSel / Math.max(pFull[i]!, 1e-12);
          if (draw() < Math.min(1.0, ratio)) {
            accepted.push([i, hatX[i]!]);
            acceptedCount += 1;
          } else {
            rejectedCount += 1;
            break;
          }
        }
        if (accepted.length > 0) {
          for (const [i, tok] of accepted) {
            xB[i] = tok;
          }
        } else {
          // Bypass-free fallback (inference.py:538-548): argmax p_full among right-context slots j != a
          const others = mPos.filter((j) => j !== a);
          if (others.length > 0) {
            let jStar = others[0]!;
            for (const j of others) {
              if (pFull[j]! > pFull[jStar]!) jStar = j;
            }
            xB[jStar] = hatX[jStar]!;
          } else {
            const verRow0 = getVerRow(0);
            const ellRowA = logits.subarray(a * vReal, (a + 1) * vReal);
            const blended = new Float32Array(vReal);
            for (let v = 0; v < vReal; v++) {
              blended[v] = 0.5 * verRow0[v]! + 0.5 * ellRowA[v]!;
            }
            const { tokens: tokF } = sampleCategoricalFp64(
              blended,
              1,
              vReal,
              [draw()],
              temp,
              vReal,
            );
            xB[a] = tokF[0]!;
          }
        }
      } else {
        // inference.py:550-552: unmask all slots with p_full >= gamma, else argmax p_full
        const highConf = mPos.filter((i) => pFull[i]! >= gamma);
        if (highConf.length > 0) {
          for (const i of highConf) {
            xB[i] = hatX[i]!;
          }
        } else {
          let best = mPos[0]!;
          for (const i of mPos) {
            if (pFull[i]! > pFull[best]!) best = i;
          }
          xB[best] = hatX[best]!;
        }
      }
    }
    return {
      armId,
      samplerKind,
      tokens: Array.from(xB),
      nfe,
      denoiseCalls: steps,
      towerACalls,
      steps, verifications: nfe - steps,
      accepted: acceptedCount,
      rejected: rejectedCount,
      ess: 1.0,
    };
  }

  // Exact Unbiased Chain-Rule TwoTower-EDLM (k=8, matching inference.py:561-666)
  const kDrafts = samplerKind === 'edlm_k4' ? 4 : 8;
  const drafts: Int32Array[] = Array.from({ length: kDrafts }, () =>
    new Int32Array(blockSize).fill(maskId),
  );
  const logPb = new Array<number>(kDrafts).fill(0);
  const logPa = new Array<number>(kDrafts).fill(0);
  let nfe = 0;
  let denoiseCalls = 0;
  let towerACalls = 0;

  for (let step = 0; step < blockSize; step++) {
    for (let d = 0; d < kDrafts; d++) {
      const xD = drafts[d]!;
      const mPos: number[] = [];
      for (let i = 0; i < blockSize; i++) if (xD[i] === maskId) mPos.push(i);
      if (mPos.length === 0) continue;
      nfe += 1;
      denoiseCalls += 1;
      const logits = denoiseSingleBlock(model, Array.from(xD), cache, {
        blockOffset: promptIds.length,
        blockSize,
        anchorTok,
      });
      const ent = exactEntropyFp32(logits, blockSize, vReal, temp, vReal);
      let bestPos = mPos[0]!;
      for (const p of mPos) if (ent[p]! < ent[bestPos]!) bestPos = p;
      const { tokens, probs } = sampleCategoricalFp64(
        logits.subarray(bestPos * vReal, (bestPos + 1) * vReal),
        1,
        vReal,
        [draw()],
        temp,
        vReal,
      );
      xD[bestPos] = tokens[0]!;
      logPb[d] = logPb[d]! + Math.log(Math.max(probs[0]!, 1e-15));
    }
  }

  // One batch-equivalent NFE; this mini executes k serial Tower A read-only calls.
  nfe += 1;
  for (let d = 0; d < kDrafts; d++) {
    const xD = drafts[d]!;
    const aFeed =
      anchorTok !== null
        ? [anchorTok, ...Array.from(xD.subarray(0, blockSize - 1))]
        : Array.from(xD);
    towerACalls += 1;
    const aOut = towerAReadonlyStep(model, aFeed, cache);
    let lpa = 0;
    for (let s = 0; s < blockSize; s++) {
      const row =
        anchorTok !== null
          ? aOut.logits.subarray(s * vocabSize, s * vocabSize + vReal)
          : s === 0
            ? lastLogits.subarray(0, vReal)
            : aOut.logits.subarray((s - 1) * vocabSize, (s - 1) * vocabSize + vReal);
      lpa += logProbFp64(row, xD[s]!, vReal, temp);
    }
    logPa[d] = lpa;
  }

  const { weights, essExactFp64 } = computeEdlmImportanceWeights(logPa, logPb);
  const uSel = draw();
  let cum = 0;
  let jStar = kDrafts - 1;
  for (let d = 0; d < kDrafts; d++) {
    cum += weights[d]!;
    if (cum > uSel) {
      jStar = d;
      break;
    }
  }
  return {
    armId,
    samplerKind,
    tokens: Array.from(drafts[jStar]!),
    nfe,
    denoiseCalls,
    towerACalls,
    accepted: blockSize,
    rejected: 0,
    ess: essExactFp64,
  };
}

// ============================================================================
// MULTI-STEP LIVE MINI TRAJECTORY (4 / 16 / 32 / 40 REAL DENOISING STEPS)
// ============================================================================

export const TT209M_MINI_STEP_PRESETS = Object.freeze([4, 16, 32, 40] as const);
export type Tt209mMiniStepPreset = (typeof TT209M_MINI_STEP_PRESETS)[number];
export const TT209M_MINI_DEFAULT_STEPS: Tt209mMiniStepPreset = 4;

export interface MiniTrajectoryStep {
  readonly stepIndex: number;
  readonly blockIndex: number;
  readonly localStep: number;
  readonly unmaskedSlot: number;
  readonly sampledTokenId: number;
  readonly sampledProb: number;
  readonly meanEntropy: number;
  readonly minEntropy: number;
  readonly cacheLen: number;
  readonly blockCommitted: boolean;
  readonly blockTokens: readonly number[];
}

export interface MiniTrajectoryRunResult {
  readonly armId: Tt209mCoreArmId;
  readonly totalSteps: number;
  readonly totalBlocks: number;
  readonly denoiseCalls: number;
  readonly towerACommitCalls: number;
  readonly finalCacheLen: number;
  readonly generatedTokens: readonly number[];
  readonly steps: readonly MiniTrajectoryStep[];
  /** Packed FP32 telemetry: [meanEntropy, minEntropy, sampledProb, cacheLen] per step */
  readonly telemetryBuffer: Float32Array;
  /** Packed FP32 per-slot entropies before unmasking: [totalSteps * blockSize] */
  readonly slotEntropies: Float32Array;
  /** Packed Int32 block token snapshots after unmasking: [totalSteps * blockSize] */
  readonly blockTokenHistory: Int32Array;
  /** Exact byte length of retained typed arrays */
  readonly byteLength: number;
}

/**
 * Executes `totalSteps` real miniature TwoTower denoising steps across `ceil(totalSteps / B)`
 * blocks (`B = 4`), committing each completed block into Tower A's frozen KV + Dilution cache
 * via `towerACommitBlock`. At `totalSteps = 4` (1 block), matches `static_t16` token-for-token
 * on the same seed.
 */
export function runMiniDenoiseTrajectory(
  model: MiniTwoTowerModel,
  totalSteps: number = TT209M_MINI_DEFAULT_STEPS,
  seed = 7777,
): MiniTrajectoryRunResult {
  if (!Number.isSafeInteger(totalSteps) || totalSteps < 1 || totalSteps > 64) {
    throw Error('Invalid mini trajectory step count');
  }
  if (!Number.isSafeInteger(seed)) {
    throw Error('Invalid mini trajectory seed');
  }

  const { armId } = model.regime;
  const { blockSize, maskId, vReal } = TT209M_MINI_CONFIG;
  const promptIds = [3, 11, 27, 42];
  const temp = 0.9;
  const rng = new DeterministicPrng(seed);

  let { cache, anchorTok } = prefillPromptForMiniModel(model, promptIds);
  const totalBlocks = Math.ceil(totalSteps / blockSize);
  const telemetryBuffer = new Float32Array(totalSteps * 4);
  const slotEntropies = new Float32Array(totalSteps * blockSize);
  const blockTokenHistory = new Int32Array(totalSteps * blockSize);
  const steps: MiniTrajectoryStep[] = [];
  const generatedTokens: number[] = [];

  let xB = new Int32Array(blockSize).fill(maskId);
  let denoiseCalls = 0;
  let towerACommitCalls = 0;

  for (let stepIndex = 0; stepIndex < totalSteps; stepIndex++) {
    const blockIndex = Math.floor(stepIndex / blockSize);
    const localStep = stepIndex % blockSize;
    if (localStep === 0) {
      xB = new Int32Array(blockSize).fill(maskId);
    }

    const mPos: number[] = [];
    for (let i = 0; i < blockSize; i++) {
      if (xB[i] === maskId) mPos.push(i);
    }
    const cacheLen = cache[0]!.seqLen;
    denoiseCalls += 1;
    const logits = denoiseSingleBlock(model, Array.from(xB), cache, {
      blockOffset: cacheLen,
      blockSize,
      anchorTok,
    });
    const ent = exactEntropyFp32(logits, blockSize, vReal, temp, vReal);
    slotEntropies.set(ent, stepIndex * blockSize);

    let bestPos = mPos[0]!;
    let bestH = ent[bestPos]!;
    let maskedHSum = 0;
    for (const p of mPos) {
      const h = ent[p]!;
      maskedHSum += h;
      if (h < bestH) {
        bestH = h;
        bestPos = p;
      }
    }
    const meanEntropy = maskedHSum / Math.max(1, mPos.length);

    const { tokens, probs } = sampleCategoricalFp64(
      logits.subarray(bestPos * vReal, (bestPos + 1) * vReal),
      1,
      vReal,
      [rng.nextFloat64()],
      temp,
      vReal,
    );
    const sampledTokenId = tokens[0]!;
    const sampledProb = probs[0]!;
    xB[bestPos] = sampledTokenId;
    blockTokenHistory.set(xB, stepIndex * blockSize);

    const blockFinished = localStep === blockSize - 1;
    let blockCommitted = false;
    if (blockFinished) {
      for (let s = 0; s < blockSize; s++) {
        generatedTokens.push(xB[s]!);
      }
      if (stepIndex + 1 < totalSteps) {
        const commitIds =
          anchorTok !== null
            ? [anchorTok, ...Array.from(xB.subarray(0, blockSize - 1))]
            : Array.from(xB);
        if (anchorTok !== null) {
          anchorTok = xB[blockSize - 1]!;
        }
        const committed = towerACommitBlock(model, commitIds, cache);
        cache = committed.newCache;
        towerACommitCalls += 1;
        blockCommitted = true;
      }
    }

    const tOff = stepIndex * 4;
    telemetryBuffer[tOff] = meanEntropy;
    telemetryBuffer[tOff + 1] = bestH;
    telemetryBuffer[tOff + 2] = sampledProb;
    telemetryBuffer[tOff + 3] = cacheLen;

    steps.push({
      stepIndex,
      blockIndex,
      localStep,
      unmaskedSlot: bestPos,
      sampledTokenId,
      sampledProb,
      meanEntropy,
      minEntropy: bestH,
      cacheLen,
      blockCommitted,
      blockTokens: Array.from(xB),
    });
  }

  // If totalSteps was not a multiple of blockSize, append any unmasked tokens from partial last block
  if (totalSteps % blockSize !== 0) {
    for (let s = 0; s < blockSize; s++) {
      if (xB[s] !== maskId) generatedTokens.push(xB[s]!);
    }
  }

  const byteLength =
    telemetryBuffer.byteLength + slotEntropies.byteLength + blockTokenHistory.byteLength;

  return {
    armId,
    totalSteps,
    totalBlocks,
    denoiseCalls,
    towerACommitCalls,
    finalCacheLen: cache[0]!.seqLen,
    generatedTokens,
    steps,
    telemetryBuffer,
    slotEntropies,
    blockTokenHistory,
    byteLength,
  };
}

export function runMiniTrajectoryForArm(
  armId: Tt209mCoreArmId,
  totalSteps: number = TT209M_MINI_DEFAULT_STEPS,
  seed = 7777,
  modelSeed = 20261204,
): MiniTrajectoryRunResult {
  if (!Number.isSafeInteger(modelSeed)) {
    throw Error('Invalid mini trajectory model seed');
  }
  const model = createMiniModelForArm(armId, modelSeed);
  return runMiniDenoiseTrajectory(model, totalSteps, seed);
}
