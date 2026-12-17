/**
 * Exact Clean-Room FP32/FP64 Mathematical Operators for Small TwoTower 209M
 * (`src/tt209m/operators.ts`).
 *
 * Parity-verified against `tests/fixtures/tt209m-reference-math-parity.json` (`cat02..cat07`):
 *   - Orthonormal DCT-II basis (`cond == 1.0`) + residual `E_slot` + MBE slot assembly
 *   - Interleaved RoPE (`traditional = true`)
 *   - LayerNorm (bias-free) & SwiGLU MLP (`down_proj(silu(gate_proj(x)) * up_proj(x))`)
 *   - Padding-safe Dilution Tower A causal prefill with exact per-block `c_blk`
 *   - Option 2C D4 additive bias (`softplus(u_beta)`, `exp(clip(u_tau, -6, 6))`) & `D2-reg`
 *   - Case B `B2` bridge (`pre_head_rms`, `A_K/B_K`, `A_V/B_V`), Cross-Head D4, & `has_prior` guard
 *   - FP32 Shannon entropy, 53-bit FP64 Inverse-CDF categorical sampler, & EDLM FP64 ESS
 *
 * Strictly zero DOM, zero WebGL, zero Node built-ins, zero `Math.random()`.
 */

export function softplusScalar(x: number): number {
  if (x > 20) return x;
  if (x < -20) return Math.exp(x);
  return Math.log1p(Math.exp(x));
}

export function siluScalar(x: number): number {
  return x / (1 + Math.exp(-x));
}

export function clipScalar(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

export function softmaxRowInPlace(
  src: Float32Array,
  srcOffset: number,
  dst: Float32Array,
  dstOffset: number,
  len: number,
): void {
  let maxVal = -Infinity;
  for (let i = 0; i < len; i++) {
    const v = src[srcOffset + i]!;
    if (v > maxVal) maxVal = v;
  }
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp(src[srcOffset + i]! - maxVal);
    dst[dstOffset + i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 0;
  for (let i = 0; i < len; i++) {
    dst[dstOffset + i] = dst[dstOffset + i]! * inv;
  }
}

/**
 * Exact orthonormal DCT-II basis `Phi` of shape `[nSlots, nSlots]` (`cond(Phi) === 1.0`).
 */
export function buildDct2Basis(nSlots: number): Float32Array {
  if (!Number.isSafeInteger(nSlots) || nSlots < 1) throw Error('Invalid slot count');
  const phi = new Float32Array(nSlots * nSlots);
  const scaleAll = Math.sqrt(2.0 / nSlots);
  const c0 = 1.0 / Math.sqrt(2.0);
  for (let n = 0; n < nSlots; n++) {
    for (let k = 0; k < nSlots; k++) {
      const ck = k === 0 ? c0 : 1.0;
      phi[n * nSlots + k] = ck * scaleAll * Math.cos((Math.PI * (n + 0.5) * k) / nSlots);
    }
  }
  return phi;
}

/**
 * `E_slot = Phi @ w_slot + delta` (`[nSlots, dModel]`).
 */
export function computeDctSlotTable(
  phi: Float32Array,
  wSlot: Float32Array,
  delta: Float32Array,
  nSlots: number,
  dModel: number,
): Float32Array {
  if (![nSlots, dModel].every(n => Number.isSafeInteger(n) && n > 0) || phi.length !== nSlots ** 2 ||
      delta.length !== nSlots * dModel || wSlot.length !== delta.length) throw Error('Invalid DCT shape');
  const out = new Float32Array(nSlots * dModel);
  for (let n = 0; n < nSlots; n++) {
    for (let d = 0; d < dModel; d++) {
      let acc = 0;
      for (let k = 0; k < nSlots; k++) {
        acc += phi[n * nSlots + k]! * wSlot[k * dModel + d]!;
      }
      out[n * dModel + d] = acc + delta[n * dModel + d]!;
    }
  }
  return out;
}

/**
 * Assemble `2B` or `1 + 2B` (Option 2C) MBE slot positional embeddings (`tiled` vs `zero_right_slot`).
 */
export function assembleMbeSlotTable(
  slotTable: Float32Array,
  slotCap: number,
  blockSize: number,
  dModel: number,
  isOption2c: boolean,
  nopeZeroRightSlot: boolean,
): Float32Array {
  if (![slotCap, blockSize, dModel].every(n => Number.isSafeInteger(n) && n > 0) ||
      slotTable.length !== slotCap * dModel || slotCap < blockSize + Number(isOption2c))
    throw Error('Insufficient MBE slot capacity');
  const winLen = isOption2c ? 2 * blockSize + 1 : 2 * blockSize;
  const out = new Float32Array(winLen * dModel);
  const leftRows = isOption2c ? blockSize + 1 : blockSize;
  if (slotCap >= winLen) {
    out.set(slotTable.subarray(0, winLen * dModel), 0);
    return out;
  }
  out.set(slotTable.subarray(0, leftRows * dModel), 0);
  if (!nopeZeroRightSlot) {
    const rightSrcStart = isOption2c ? 1 : 0;
    out.set(
      slotTable.subarray(rightSrcStart * dModel, (rightSrcStart + blockSize) * dModel),
      leftRows * dModel,
    );
  }
  return out;
}

/**
 * Interleaved RoPE (`traditional = true`), shape `[bs, nHeads, seqLen, headDim]`.
 */
export function applyInterleavedRope(
  x: Float32Array,
  bs: number,
  nHeads: number,
  seqLen: number,
  headDim: number,
  posIds: Int32Array | readonly number[],
  theta: number,
): Float32Array {
  const half = headDim >> 1;
  const invFreq = new Float64Array(half);
  for (let i = 0; i < half; i++) {
    invFreq[i] = 1.0 / Math.pow(theta, (2.0 * i) / headDim);
  }
  const out = new Float32Array(x.length);
  for (let b = 0; b < bs; b++) {
    for (let h = 0; h < nHeads; h++) {
      for (let t = 0; t < seqLen; t++) {
        const pos = posIds[b * seqLen + t] ?? posIds[t] ?? t;
        const base = ((b * nHeads + h) * seqLen + t) * headDim;
        for (let i = 0; i < half; i++) {
          const angle = pos * invFreq[i]!;
          const c = Math.cos(angle);
          const s = Math.sin(angle);
          const xe = x[base + i * 2]!;
          const xo = x[base + i * 2 + 1]!;
          out[base + i * 2] = xe * c - xo * s;
          out[base + i * 2 + 1] = xe * s + xo * c;
        }
      }
    }
  }
  return out;
}

/**
 * Bias-free LayerNorm matching `mx.fast.layer_norm(..., bias=None, eps=1e-5)`.
 */
export function layerNormNoBias(
  x: Float32Array,
  weight: Float32Array,
  rows: number,
  dModel: number,
  eps = 1e-5,
): Float32Array {
  const out = new Float32Array(rows * dModel);
  for (let r = 0; r < rows; r++) {
    const off = r * dModel;
    let sum = 0;
    for (let c = 0; c < dModel; c++) sum += x[off + c]!;
    const mean = sum / dModel;
    let varSum = 0;
    for (let c = 0; c < dModel; c++) {
      const diff = x[off + c]! - mean;
      varSum += diff * diff;
    }
    const invStd = 1.0 / Math.sqrt(varSum / dModel + eps);
    for (let c = 0; c < dModel; c++) {
      out[off + c] = (x[off + c]! - mean) * invStd * weight[c]!;
    }
  }
  return out;
}

/**
 * Linear projection `x [rows, inDim] @ W^T [inDim, outDim]` where `W` has shape `[outDim, inDim]`.
 */
export function linearNoBias(
  x: Float32Array,
  weight: Float32Array,
  rows: number,
  inDim: number,
  outDim: number,
): Float32Array {
  const out = new Float32Array(rows * outDim);
  for (let r = 0; r < rows; r++) {
    const xOff = r * inDim;
    const oOff = r * outDim;
    for (let o = 0; o < outDim; o++) {
      const wOff = o * inDim;
      let acc = 0;
      for (let i = 0; i < inDim; i++) {
        acc += x[xOff + i]! * weight[wOff + i]!;
      }
      out[oOff + o] = acc;
    }
  }
  return out;
}

/**
 * Royer `SwiGLUMLP`: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
 */
export function swigluMlp(
  x: Float32Array,
  wGate: Float32Array,
  wUp: Float32Array,
  wDown: Float32Array,
  rows: number,
  dModel: number,
  ffnHidden: number,
): Float32Array {
  const g = linearNoBias(x, wGate, rows, dModel, ffnHidden);
  const u = linearNoBias(x, wUp, rows, dModel, ffnHidden);
  const hid = new Float32Array(rows * ffnHidden);
  for (let i = 0; i < hid.length; i++) {
    hid[i] = siluScalar(g[i]!) * u[i]!;
  }
  return linearNoBias(hid, wDown, rows, ffnHidden, dModel);
}

/**
 * Padding-safe causal Dilution Tower A prefill returning `{ oA, cBlk }`.
 * Shapes: `qA, kA, vA`: `[bs, H, L, dH]`; `oA`: `[bs, H, L, dH]`; `cBlk`: `[bs, H, L/B, L]`.
 */
export function dilutionTowerALayerPrefill(
  qA: Float32Array,
  kA: Float32Array,
  vA: Float32Array,
  bs: number,
  nHeads: number,
  seqLen: number,
  headDim: number,
  docId: Int32Array | readonly number[],
  valid: readonly boolean[],
  chunkId: Int32Array | readonly number[],
  isSpliced: readonly boolean[],
  blockSize: number,
  eps = 1e-9,
): { readonly oA: Float32Array; readonly cBlk: Float32Array } {
  const nB = Math.floor(seqLen / blockSize);
  const scale = 1.0 / Math.sqrt(headDim);
  const oA = new Float32Array(bs * nHeads * seqLen * headDim);
  const cBlk = new Float32Array(bs * nHeads * nB * seqLen);

  const scoresRow = new Float32Array(seqLen);
  const pAll = new Float32Array(seqLen * seqLen);
  const cInc = new Float32Array(seqLen * seqLen);
  const shareRow = new Float32Array(seqLen);

  for (let b = 0; b < bs; b++) {
    const spliced = Boolean(isSpliced[b]);
    for (let h = 0; h < nHeads; h++) {
      const headBase = (b * nHeads + h) * seqLen * headDim;
      // 1. Causal masked softmax probabilities pAll [seqLen, seqLen]
      for (let qi = 0; qi < seqLen; qi++) {
        const vq = Boolean(valid[b * seqLen + qi]);
        const dq = docId[b * seqLen + qi]!;
        const cq = chunkId[b * seqLen + qi]!;
        const qOff = headBase + qi * headDim;
        for (let kj = 0; kj < seqLen; kj++) {
          const vk = Boolean(valid[b * seqLen + kj]);
          const dk = docId[b * seqLen + kj]!;
          const ck = chunkId[b * seqLen + kj]!;
          const allowReal = qi >= kj && dk === dq && (!spliced || ck === cq) && vq && vk;
          const allowMask = allowReal || (qi === kj && !vq);
          if (!allowMask) {
            scoresRow[kj] = -1e9;
          } else {
            const kOff = headBase + kj * headDim;
            let dot = 0;
            for (let d = 0; d < headDim; d++) {
              dot += qA[qOff + d]! * kA[kOff + d]!;
            }
            scoresRow[kj] = dot * scale;
          }
        }
        softmaxRowInPlace(scoresRow, 0, pAll, qi * seqLen, seqLen);
      }

      // 2. Clean cumulative demand along query axis
      for (let kj = 0; kj < seqLen; kj++) {
        let running = 0;
        for (let qi = 0; qi < seqLen; qi++) {
          const vq = valid[b * seqLen + qi] ? 1.0 : 0.0;
          running += pAll[qi * seqLen + kj]! * vq;
          cInc[qi * seqLen + kj] = running;
        }
      }

      // 3. Dilution share s_a = p / (c_excl + p + eps), renormalize, weighted sum
      for (let qi = 0; qi < seqLen; qi++) {
        const vq = valid[b * seqLen + qi] ? 1.0 : 0.0;
        let shareSum = 0;
        for (let kj = 0; kj < seqLen; kj++) {
          const p = pAll[qi * seqLen + kj]!;
          const cExcl = cInc[qi * seqLen + kj]! - p * vq;
          const s = p / (cExcl + p + eps);
          shareRow[kj] = s;
          shareSum += s;
        }
        const invShare = 1.0 / (shareSum + eps);
        const oOff = headBase + qi * headDim;
        for (let d = 0; d < headDim; d++) {
          let acc = 0;
          for (let kj = 0; kj < seqLen; kj++) {
            const a = shareRow[kj]! * invShare;
            acc += a * vA[headBase + kj * headDim + d]!;
          }
          oA[oOff + d] = acc;
        }
      }

      // 4. Exact per-block c_blk: block 0 = 0; block blk > 0 = c_inc[blk * B - 1, :]
      const cbHeadBase = (b * nHeads + h) * nB * seqLen;
      for (let blk = 1; blk < nB; blk++) {
        const srcRow = (blk * blockSize - 1) * seqLen;
        const dstRow = cbHeadBase + blk * seqLen;
        for (let kj = 0; kj < seqLen; kj++) {
          cBlk[dstRow + kj] = cInc[srcRow + kj]!;
        }
      }
    }
  }

  return { oA, cBlk };
}

export function computeD4Params(
  uBeta: Float32Array,
  uTau: Float32Array,
): { readonly beta: Float32Array; readonly tauClipped: Float32Array; readonly invTau: Float32Array } {
  const n = uBeta.length;
  const beta = new Float32Array(n);
  const tauClipped = new Float32Array(n);
  const invTau = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    beta[i] = softplusScalar(uBeta[i]!);
    const tc = clipScalar(uTau[i]!, -6.0, 6.0);
    tauClipped[i] = Math.exp(tc);
    invTau[i] = Math.exp(-tc);
  }
  return { beta, tauClipped, invTau };
}

/**
 * Compute per-block Option D4 bias `-beta[h] * log1p(max(c_blk, 0) * inv_tau[h])`.
 * `cBlk` shape `[bs, nHeads, nB, L]`.
 */
export function computeD4BiasPerBlock(
  betaLayer: Float32Array,
  invTauLayer: Float32Array,
  cBlk: Float32Array,
  bs: number,
  nHeads: number,
  nB: number,
  lA: number,
): Float32Array {
  const out = new Float32Array(bs * nHeads * nB * lA);
  for (let b = 0; b < bs; b++) {
    for (let h = 0; h < nHeads; h++) {
      const beta = betaLayer[h]!;
      const invT = invTauLayer[h]!;
      for (let blk = 0; blk < nB; blk++) {
        const off = ((b * nHeads + h) * nB + blk) * lA;
        for (let j = 0; j < lA; j++) {
          const c = Math.max(cBlk[off + j]!, 0.0);
          out[off + j] = -beta * Math.log1p(c * invT);
        }
      }
    }
  }
  return out;
}

/**
 * Exact `D2-reg` (`tau_B = 1.0`) floored order-symmetric bidirectional Dilution attention.
 */
export function d2RegTwoTowerAttention(
  qB: Float32Array,
  kA: Float32Array,
  vA: Float32Array,
  kB: Float32Array,
  vB: Float32Array,
  cBlk: Float32Array,
  boolMask: readonly boolean[],
  validQ: readonly boolean[],
  bs: number,
  nHeads: number,
  tQ: number,
  lA: number,
  headDim: number,
  blockSize: number,
  scale: number,
  tauB = 1.0,
  eps = 1e-6,
  slotLen?: number,
): { readonly y: Float32Array; readonly attn: Float32Array } {
  const sLen = slotLen ?? blockSize;
  const nB = Math.floor(tQ / sLen);
  const kTotal = lA + tQ;
  const y = new Float32Array(bs * nHeads * tQ * headDim);
  const attn = new Float32Array(bs * nHeads * tQ * kTotal);

  const scoresRow = new Float32Array(kTotal);
  const pMat = new Float32Array(tQ * kTotal);
  const blkPrefSum = new Float32Array(nB * lA);
  const inKeySum = new Float32Array(tQ);
  const sRow = new Float32Array(kTotal);

  for (let b = 0; b < bs; b++) {
    for (let h = 0; h < nHeads; h++) {
      const qOffBase = (b * nHeads + h) * tQ * headDim;
      const kaOffBase = (b * nHeads + h) * lA * headDim;
      const kbOffBase = (b * nHeads + h) * tQ * headDim;

      blkPrefSum.fill(0);
      inKeySum.fill(0);

      for (let qi = 0; qi < tQ; qi++) {
        const blk = Math.floor(qi / sLen);
        const qOff = qOffBase + qi * headDim;
        for (let j = 0; j < lA; j++) {
          const allow = boolMask[(b * tQ + qi) * kTotal + j]!;
          if (!allow) {
            scoresRow[j] = -1e9;
          } else {
            let dot = 0;
            const kOff = kaOffBase + j * headDim;
            for (let d = 0; d < headDim; d++) dot += qB[qOff + d]! * kA[kOff + d]!;
            scoresRow[j] = dot * scale;
          }
        }
        for (let k = 0; k < tQ; k++) {
          const allow = boolMask[(b * tQ + qi) * kTotal + lA + k]!;
          if (!allow) {
            scoresRow[lA + k] = -1e9;
          } else {
            let dot = 0;
            const kOff = kbOffBase + k * headDim;
            for (let d = 0; d < headDim; d++) dot += qB[qOff + d]! * kB[kOff + d]!;
            scoresRow[lA + k] = dot * scale;
          }
        }
        softmaxRowInPlace(scoresRow, 0, pMat, qi * kTotal, kTotal);
        if (validQ[b * tQ + qi]) {
          for (let j = 0; j < lA; j++) {
            blkPrefSum[blk * lA + j] = blkPrefSum[blk * lA + j]! + pMat[qi * kTotal + j]!;
          }
          for (let k = 0; k < tQ; k++) {
            inKeySum[k] = inKeySum[k]! + pMat[qi * kTotal + lA + k]!;
          }
        }
      }

      const cbHeadBase = (b * nHeads + h) * nB * lA;
      for (let qi = 0; qi < tQ; qi++) {
        const blk = Math.floor(qi / sLen);
        let sSum = 0;
        for (let j = 0; j < lA; j++) {
          const p = pMat[qi * kTotal + j]!;
          const cPrior = Math.max(cBlk[cbHeadBase + blk * lA + j]!, 0.0);
          const denom = cPrior + blkPrefSum[blk * lA + j]! + eps;
          const s = p / denom;
          sRow[j] = s;
          sSum += s;
        }
        for (let k = 0; k < tQ; k++) {
          const p = pMat[qi * kTotal + lA + k]!;
          const denom = Math.max(tauB, inKeySum[k]!) + eps;
          const s = p / denom;
          sRow[lA + k] = s;
          sSum += s;
        }
        const invSum = 1.0 / (sSum + eps);
        const attnOff = ((b * nHeads + h) * tQ + qi) * kTotal;
        for (let j = 0; j < kTotal; j++) {
          attn[attnOff + j] = sRow[j]! * invSum;
        }
        const yOff = qOffBase + qi * headDim;
        for (let d = 0; d < headDim; d++) {
          let acc = 0;
          for (let j = 0; j < lA; j++) {
            acc += attn[attnOff + j]! * vA[kaOffBase + j * headDim + d]!;
          }
          for (let k = 0; k < tQ; k++) {
            acc += attn[attnOff + lA + k]! * vB[kbOffBase + k * headDim + d]!;
          }
          y[yOff + d] = acc;
        }
      }
    }
  }

  return { y, attn };
}

export interface CaseBBridgeWeights {
  readonly gammaK: Float32Array;
  readonly gammaV: Float32Array;
  readonly aK: Float32Array;
  readonly bK: Float32Array;
  readonly aV: Float32Array;
  readonly bV: Float32Array;
  readonly alpha: Float32Array;
  readonly uDil: Float32Array | null;
  readonly uTau: Float32Array | null;
}

function normAndProjectKv(
  kv: Float32Array,
  gamma: Float32Array,
  aMat: Float32Array,
  bMat: Float32Array,
  bs: number,
  hA: number,
  nTok: number,
  dHa: number,
  hB: number,
  dHb: number,
  rank: number,
  eps: number,
): Float32Array {
  const dA = hA * dHa;
  const dB = hB * dHb;
  const flatNorm = new Float32Array(bs * nTok * dA);
  for (let b = 0; b < bs; b++) {
    for (let h = 0; h < hA; h++) {
      for (let t = 0; t < nTok; t++) {
        const srcOff = ((b * hA + h) * nTok + t) * dHa;
        let sq = 0;
        for (let d = 0; d < dHa; d++) {
          const val = kv[srcOff + d]!;
          sq += val * val;
        }
        const invRms = 1.0 / Math.sqrt(sq / dHa + eps);
        const dstOff = (b * nTok + t) * dA + h * dHa;
        const gOff = h * dHa;
        for (let d = 0; d < dHa; d++) {
          flatNorm[dstOff + d] = kv[srcOff + d]! * invRms * gamma[gOff + d]!;
        }
      }
    }
  }

  const out = new Float32Array(bs * hB * nTok * dHb);
  const low = new Float32Array(rank);
  for (let b = 0; b < bs; b++) {
    for (let t = 0; t < nTok; t++) {
      const fOff = (b * nTok + t) * dA;
      for (let r = 0; r < rank; r++) {
        let acc = 0;
        for (let i = 0; i < dA; i++) acc += flatNorm[fOff + i]! * aMat[i * rank + r]!;
        low[r] = acc;
      }
      for (let hb = 0; hb < hB; hb++) {
        const oOff = ((b * hB + hb) * nTok + t) * dHb;
        for (let db = 0; db < dHb; db++) {
          const col = hb * dHb + db;
          let acc = 0;
          for (let r = 0; r < rank; r++) acc += low[r]! * bMat[r * dB + col]!;
          out[oOff + db] = acc;
        }
      }
    }
  }
  return out;
}

export function projectCaseBBridgeKv(
  kA: Float32Array,
  vA: Float32Array,
  weights: CaseBBridgeWeights,
  bs: number,
  hA: number,
  nTok: number,
  dHa: number,
  hB: number,
  dHb: number,
  rank: number,
  eps = 1e-6,
): { readonly kTilde: Float32Array; readonly vTilde: Float32Array } {
  const kTilde = normAndProjectKv(
    kA,
    weights.gammaK,
    weights.aK,
    weights.bK,
    bs,
    hA,
    nTok,
    dHa,
    hB,
    dHb,
    rank,
    eps,
  );
  const vTilde = normAndProjectKv(
    vA,
    weights.gammaV,
    weights.aV,
    weights.bV,
    bs,
    hA,
    nTok,
    dHa,
    hB,
    dHb,
    rank,
    eps,
  );
  return { kTilde, vTilde };
}

export function computeCrossD4Bias(
  uDil: Float32Array,
  uTau: Float32Array,
  cBlk: Float32Array,
  bs: number,
  hA: number,
  hB: number,
  nB: number,
  lA: number,
  slotLen: number,
): Float32Array {
  const wDil = new Float32Array(hB * hA);
  for (let i = 0; i < wDil.length; i++) wDil[i] = softplusScalar(uDil[i]!);
  const invTau = new Float32Array(hA);
  for (let ha = 0; ha < hA; ha++) invTau[ha] = Math.exp(-clipScalar(uTau[ha]!, -6.0, 6.0));

  const out = new Float32Array(bs * hB * nB * slotLen * lA);
  for (let b = 0; b < bs; b++) {
    for (let blk = 0; blk < nB; blk++) {
      for (let hb = 0; hb < hB; hb++) {
        for (let j = 0; j < lA; j++) {
          let sum = 0;
          for (let ha = 0; ha < hA; ha++) {
            const c = Math.max(cBlk[((b * hA + ha) * nB + blk) * lA + j]!, 0.0);
            const ua = Math.log1p(c * invTau[ha]!);
            sum += wDil[hb * hA + ha]! * ua;
          }
          const biasVal = -sum;
          for (let s = 0; s < slotLen; s++) {
            const qIdx = blk * slotLen + s;
            out[((b * hB + hb) * (nB * slotLen) + qIdx) * lA + j] = biasVal;
          }
        }
      }
    }
  }
  return out;
}

export function forwardCaseBCrossAttention(
  qUnrot: Float32Array,
  kA: Float32Array,
  vA: Float32Array,
  weights: CaseBBridgeWeights,
  crossAllow: readonly boolean[] | null,
  bs: number,
  hA: number,
  dHa: number,
  hB: number,
  dHb: number,
  tQ: number,
  lA: number,
  rank: number,
  scale: number,
  cBlk: Float32Array | null,
  slotLen: number,
  eps = 1e-6,
): Float32Array {
  if (lA === 0) return new Float32Array(qUnrot.length);
  const { kTilde, vTilde } = projectCaseBBridgeKv(
    kA,
    vA,
    weights,
    bs,
    hA,
    lA,
    dHa,
    hB,
    dHb,
    rank,
    eps,
  );
  const nB = Math.max(1, Math.floor(tQ / slotLen));
  const d4Bias =
    weights.uDil && weights.uTau && cBlk
      ? computeCrossD4Bias(weights.uDil, weights.uTau, cBlk, bs, hA, hB, nB, lA, slotLen)
      : null;

  const out = new Float32Array(bs * hB * tQ * dHb);
  const scores = new Float32Array(lA);
  const probs = new Float32Array(lA);

  for (let b = 0; b < bs; b++) {
    for (let qi = 0; qi < tQ; qi++) {
      let hasPrior = true;
      if (crossAllow !== null) {
        hasPrior = false;
        for (let j = 0; j < lA; j++) {
          if (crossAllow[(b * tQ + qi) * lA + j]) {
            hasPrior = true;
            break;
          }
        }
      }
      const mPrior = hasPrior ? 1.0 : 0.0;
      for (let hb = 0; hb < hB; hb++) {
        const qOff = ((b * hB + hb) * tQ + qi) * dHb;
        const gate = Math.tanh(weights.alpha[hb]!);
        for (let j = 0; j < lA; j++) {
          const allow = crossAllow === null ? true : Boolean(crossAllow[(b * tQ + qi) * lA + j]);
          const safeAllow = allow || (!hasPrior && j === 0);
          if (!safeAllow) {
            scores[j] = -1e9;
          } else {
            let dot = 0;
            const kOff = ((b * hB + hb) * lA + j) * dHb;
            for (let d = 0; d < dHb; d++) dot += qUnrot[qOff + d]! * kTilde[kOff + d]!;
            let s = dot * scale;
            if (d4Bias) {
              s += d4Bias[((b * hB + hb) * tQ + qi) * lA + j]!;
            }
            scores[j] = s;
          }
        }
        softmaxRowInPlace(scores, 0, probs, 0, lA);
        const oOff = ((b * hB + hb) * tQ + qi) * dHb;
        for (let d = 0; d < dHb; d++) {
          let acc = 0;
          for (let j = 0; j < lA; j++) {
            acc += probs[j]! * vTilde[((b * hB + hb) * lA + j) * dHb + d]!;
          }
          out[oOff + d] = mPrior * gate * acc;
        }
      }
    }
  }
  return out;
}

function validateDistribution(logits: Float32Array, rows: number, stride: number, temp: number, vocab: number) {
  if (![rows, stride, vocab].every(n => Number.isSafeInteger(n) && n > 0) ||
      vocab > stride || logits.length !== rows * stride || !Number.isFinite(temp) || temp < 0 ||
      !logits.every(v => Number.isFinite(v / (temp || 1)))) throw Error('Invalid sampling distribution');
}

/**
 * Exact Shannon entropy `H(p)` in nats over `[0..vReal-1]` in FP32.
 */
export function exactEntropyFp32(
  logits2d: Float32Array,
  rows: number,
  vocabStride: number,
  temp: number,
  vReal: number,
): Float32Array {
  validateDistribution(logits2d, rows, vocabStride, temp, vReal);
  const tEff = temp <= 0 ? 1.0 : temp;
  const out = new Float32Array(rows);
  const scaled = new Float64Array(vReal);
  for (let r = 0; r < rows; r++) {
    const off = r * vocabStride;
    let maxVal = -Infinity;
    for (let v = 0; v < vReal; v++) {
      const x = logits2d[off + v]! / tEff;
      scaled[v] = x;
      if (x > maxVal) maxVal = x;
    }
    let sumExp = 0;
    for (let v = 0; v < vReal; v++) {
      sumExp += Math.exp(scaled[v]! - maxVal);
    }
    const logZ = maxVal + Math.log(sumExp);
    let h = 0;
    for (let v = 0; v < vReal; v++) {
      const logP = scaled[v]! - logZ;
      const p = Math.exp(logP);
      h -= p * logP;
    }
    out[r] = h;
  }
  return out;
}

/**
 * Exact 53-bit FP64 Inverse-CDF categorical sampler matching `sample_categorical_fp64_cpu`.
 */
export function sampleCategoricalFp64(
  logits2d: Float32Array,
  rows: number,
  vocabStride: number,
  uDraws: readonly number[],
  temp: number,
  vReal: number,
): { readonly tokens: Int32Array; readonly probs: Float32Array } {
  validateDistribution(logits2d, rows, vocabStride, temp, vReal);
  if ((uDraws.length !== rows && !(temp === 0 && uDraws.length === 0)) ||
      !uDraws.every(u => Number.isFinite(u) && u >= 0 && u < 1)) throw Error('Invalid categorical draw');
  const tokens = new Int32Array(rows);
  const probs = new Float32Array(rows);
  const p = new Float64Array(vReal);

  for (let r = 0; r < rows; r++) {
    const off = r * vocabStride;
    const tEff = temp <= 0 ? 1.0 : temp;
    let maxVal = -Infinity;
    let bestTok = 0;
    for (let v = 0; v < vReal; v++) {
      const val = logits2d[off + v]! / tEff;
      p[v] = val;
      if (val > maxVal) {
        maxVal = val;
        bestTok = v;
      }
    }
    let sum = 0;
    for (let v = 0; v < vReal; v++) {
      const e = Math.exp(p[v]! - maxVal);
      p[v] = e;
      sum += e;
    }
    for (let v = 0; v < vReal; v++) {
      p[v] = p[v]! / sum;
    }

    if (temp <= 0) {
      tokens[r] = bestTok;
      probs[r] = p[bestTok]!;
      continue;
    }

    const u = uDraws[r]!;
    let cum = 0;
    let chosen = vReal - 1;
    for (let v = 0; v < vReal; v++) {
      cum += p[v]!;
      if (cum > u) {
        chosen = v;
        break;
      }
    }
    tokens[r] = chosen;
    probs[r] = p[chosen]!;
  }
  return { tokens, probs };
}

/**
 * Exact FP64 EDLM normalized importance weights & Effective Sample Size (`ESS = 1 / sum(w^2)`).
 */
export function computeEdlmImportanceWeights(
  logPa: readonly number[],
  logPb: readonly number[],
): { readonly weights: Float64Array; readonly essExactFp64: number } {
  const k = logPa.length;
  if (k === 0 || logPb.length !== k || !logPa.every((a, i) => Number.isFinite(a - logPb[i])))
    throw Error('Invalid importance weights');
  const lw = new Float64Array(k);
  let maxLw = -Infinity;
  for (let i = 0; i < k; i++) {
    const diff = logPa[i]! - logPb[i]!;
    lw[i] = diff;
    if (diff > maxLw) maxLw = diff;
  }
  let sumW = 0;
  for (let i = 0; i < k; i++) {
    const w = Math.exp(lw[i]! - maxLw);
    lw[i] = w;
    sumW += w;
  }
  let sumSq = 0;
  for (let i = 0; i < k; i++) {
    const wn = lw[i]! / sumW;
    lw[i] = wn;
    sumSq += wn * wn;
  }
  return {
    weights: lw,
    essExactFp64: sumSq > 0 ? 1.0 / sumSq : 1.0,
  };
}
