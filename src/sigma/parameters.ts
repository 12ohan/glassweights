/**
 * Deterministic FullDepth-Narrow Parameter Initialization, Pure-TypeScript SHA-256 Digest,
 * Canonical Tensor Enumeration & Byte-Accounting for NVIDIA Nemotron-Labs-Sigma (3B / 8B)
 * (`src/sigma/parameters.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§3, §4, §7, §10, §14).
 *   - Co-resident `FullDepth-Narrow` miniature weights:
 *       C1 (3B): 26L, d=24, d_q=32, d_kv=8, d_ff=72, d_e=16, d_sin=64, V=256, r=2, P_B=32
 *       C2 (8B): 34L, d=32, d_q=32, d_kv=8, d_ff=112, d_e=16, d_sin=64, V=256, r=2, P_B=32
 *   - Pure-TypeScript FIPS 180-4 SHA-256 (`sha256Hex`) — zero Node crypto imports so browser
 *     and Node produce bit-exact digests matching PyTorch parity export scripts.
 *   - 100% clean-room original TypeScript — zero DOM, WebGL, Node built-ins, ambient RNG, or sibling imports.
 */

import {
  SIGMA_MINI_CONFIGS,
  SIGMA_SCHEDULE_PRESETS,
  SIGMA_WEIGHT_DIGEST_MAGIC,
} from './spec';
import { createSigmaPrng } from './prng';
import type {
  SigmaCanonicalWeightTensor,
  SigmaCoResidentWeights,
  SigmaDrafterAdapter,
  SigmaDrafterLayerLora,
  SigmaLayerWeights,
  SigmaLegacyMlpWeights,
  SigmaModelScale,
  SigmaPrng,
  SigmaWeights,
} from './types';

// ============================================================================
// PURE-TYPESCRIPT FIPS 180-4 SHA-256 (ZERO NODE CRYPTO, BROWSER = NODE BIT-EXACT)
// ============================================================================

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

const SHA256_H0 = new Uint32Array([
  0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
  0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
]);

const HEX_DIGITS = '0123456789abcdef';

function rotr32(x: number, n: number): number {
  return ((x >>> n) | (x << (32 - n))) >>> 0;
}

class Sha256Hasher {
  private readonly h = new Uint32Array(SHA256_H0);
  private readonly w = new Uint32Array(64);
  private readonly block = new Uint8Array(64);
  private blockOffset = 0;
  private totalBytes = 0;

  update(bytes: Uint8Array): void {
    let offset = 0;
    const len = bytes.length;
    this.totalBytes += len;

    if (this.blockOffset > 0) {
      const need = 64 - this.blockOffset;
      if (len < need) {
        this.block.set(bytes, this.blockOffset);
        this.blockOffset += len;
        return;
      }
      this.block.set(bytes.subarray(0, need), this.blockOffset);
      this.compressBlock(this.block, 0);
      this.blockOffset = 0;
      offset = need;
    }

    while (offset + 64 <= len) {
      this.compressBlock(bytes, offset);
      offset += 64;
    }

    if (offset < len) {
      this.block.set(bytes.subarray(offset), 0);
      this.blockOffset = len - offset;
    }
  }

  updateAscii(text: string): void {
    const out = new Uint8Array(text.length);
    for (let i = 0; i < text.length; i++) {
      out[i] = text.charCodeAt(i) & 0xff;
    }
    this.update(out);
  }

  digestHex(): string {
    const totalBytes = this.totalBytes;
    const block = this.block;
    let pos = this.blockOffset;

    block[pos++] = 0x80;
    if (pos > 56) {
      block.fill(0, pos, 64);
      this.compressBlock(block, 0);
      pos = 0;
    }
    block.fill(0, pos, 56);

    // 64-bit big-endian bit length = totalBytes * 8
    const bitLenHi = Math.floor(totalBytes / 0x20000000) >>> 0;
    const bitLenLo = (totalBytes << 3) >>> 0;
    block[56] = (bitLenHi >>> 24) & 0xff;
    block[57] = (bitLenHi >>> 16) & 0xff;
    block[58] = (bitLenHi >>> 8) & 0xff;
    block[59] = bitLenHi & 0xff;
    block[60] = (bitLenLo >>> 24) & 0xff;
    block[61] = (bitLenLo >>> 16) & 0xff;
    block[62] = (bitLenLo >>> 8) & 0xff;
    block[63] = bitLenLo & 0xff;
    this.compressBlock(block, 0);

    let hex = '';
    for (let i = 0; i < 8; i++) {
      const word = this.h[i];
      for (let shift = 28; shift >= 0; shift -= 4) {
        hex += HEX_DIGITS[(word >>> shift) & 0xf];
      }
    }
    return hex;
  }

  private compressBlock(src: Uint8Array, offset: number): void {
    const w = this.w;
    for (let i = 0; i < 16; i++) {
      const j = offset + (i << 2);
      w[i] =
        ((src[j] << 24) |
          (src[j + 1] << 16) |
          (src[j + 2] << 8) |
          src[j + 3]) >>>
        0;
    }
    for (let i = 16; i < 64; i++) {
      const w15 = w[i - 15];
      const w2 = w[i - 2];
      const s0 = (rotr32(w15, 7) ^ rotr32(w15, 18) ^ (w15 >>> 3)) >>> 0;
      const s1 = (rotr32(w2, 17) ^ rotr32(w2, 19) ^ (w2 >>> 10)) >>> 0;
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = this.h[0];
    let b = this.h[1];
    let c = this.h[2];
    let d = this.h[3];
    let e = this.h[4];
    let f = this.h[5];
    let g = this.h[6];
    let h = this.h[7];

    for (let i = 0; i < 64; i++) {
      const S1 = (rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)) >>> 0;
      const ch = ((e & f) ^ (~e & g)) >>> 0;
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = (rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)) >>> 0;
      const maj = ((a & b) ^ (a & c) ^ (b & c)) >>> 0;
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    this.h[0] = (this.h[0] + a) >>> 0;
    this.h[1] = (this.h[1] + b) >>> 0;
    this.h[2] = (this.h[2] + c) >>> 0;
    this.h[3] = (this.h[3] + d) >>> 0;
    this.h[4] = (this.h[4] + e) >>> 0;
    this.h[5] = (this.h[5] + f) >>> 0;
    this.h[6] = (this.h[6] + g) >>> 0;
    this.h[7] = (this.h[7] + h) >>> 0;
  }
}

/**
 * Pure-TypeScript FIPS 180-4 SHA-256 returning a 64-character lowercase hex digest.
 */
export function sha256Hex(bytes: Uint8Array): string {
  const hasher = new Sha256Hasher();
  hasher.update(bytes);
  return hasher.digestHex();
}

// ============================================================================
// ENDIAN-SAFE LITTLE-ENDIAN SERIALIZATION & CANONICAL WEIGHT HASHING
// ============================================================================

const IS_LITTLE_ENDIAN =
  new Uint8Array(new Uint16Array([0x00ff]).buffer)[0] === 0xff;

function typedArrayToLittleEndianBytes(data: Float32Array | Float64Array): Uint8Array {
  if (IS_LITTLE_ENDIAN) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  }
  const out = new Uint8Array(data.byteLength);
  const view = new DataView(out.buffer);
  if (data instanceof Float32Array) {
    for (let i = 0; i < data.length; i++) {
      view.setFloat32(i * 4, data[i], true);
    }
  } else {
    for (let i = 0; i < data.length; i++) {
      view.setFloat64(i * 8, data[i], true);
    }
  }
  return out;
}

/**
 * Enumerates every canonical weight tensor of a `SigmaWeights` instance in strict
 * deterministic order for both SHA-256 identity hashing and `SIGMA2` PyTorch parity export.
 */
export function listCanonicalSigmaWeightTensors(
  weights: Omit<SigmaWeights, 'weightHash'>,
): readonly SigmaCanonicalWeightTensor[] {
  const cfg = weights.config;
  const d = cfg.hiddenSize;
  const dQ = cfg.qProjOutDim;
  const dKv = cfg.kvProjOutDim;
  const dFf = cfg.intermediateSize;
  const dE = cfg.latentDim;
  const dSin = cfg.sinusoidalDim;
  const V = cfg.vocabSize;
  const r = weights.drafter.rank;

  const tensors: SigmaCanonicalWeightTensor[] = [
    { name: 'embed_tokens', dtype: 'float32', shape: [V, d], data: weights.embedTokens },
    { name: 'diffusion_head', dtype: 'float32', shape: [V, d], data: weights.diffusionHead },
    { name: 'ar_head', dtype: 'float32', shape: [V, d], data: weights.arHead },
    { name: 'final_norm', dtype: 'float32', shape: [d], data: weights.finalNorm },
    { name: 'e_raw', dtype: 'float32', shape: [V, dE], data: weights.eRaw },
    { name: 'e_tilde', dtype: 'float32', shape: [V, dE], data: weights.eTilde },
    { name: 'a_z', dtype: 'float32', shape: [d, dE], data: weights.aZ },
    { name: 'a_c', dtype: 'float32', shape: [d, dE], data: weights.aC },
    { name: 'a_t', dtype: 'float32', shape: [d, dSin], data: weights.aT },
    {
      name: 'bernstein_increments',
      dtype: 'float64',
      shape: [weights.bernsteinIncrements.length],
      data: weights.bernsteinIncrements,
    },
    {
      name: 'gamma_bounds',
      dtype: 'float64',
      shape: [2],
      data: new Float64Array([weights.gammaBounds[0], weights.gammaBounds[1]]),
    },
    {
      name: 'legacy_mlp.w1',
      dtype: 'float64',
      shape: [weights.legacyMlp.hiddenDim],
      data: weights.legacyMlp.w1,
    },
    {
      name: 'legacy_mlp.b1',
      dtype: 'float64',
      shape: [weights.legacyMlp.hiddenDim],
      data: weights.legacyMlp.b1,
    },
    {
      name: 'legacy_mlp.w2',
      dtype: 'float64',
      shape: [weights.legacyMlp.hiddenDim],
      data: weights.legacyMlp.w2,
    },
  ];

  for (let i = 0; i < weights.layers.length; i++) {
    const layer = weights.layers[i];
    const prefix = `layers.${i}`;
    tensors.push(
      { name: `${prefix}.norm1`, dtype: 'float32', shape: [d], data: layer.norm1 },
      { name: `${prefix}.norm2`, dtype: 'float32', shape: [d], data: layer.norm2 },
      { name: `${prefix}.w_q`, dtype: 'float32', shape: [dQ, d], data: layer.wQ },
      { name: `${prefix}.w_k`, dtype: 'float32', shape: [dKv, d], data: layer.wK },
      { name: `${prefix}.w_v`, dtype: 'float32', shape: [dKv, d], data: layer.wV },
      { name: `${prefix}.w_o`, dtype: 'float32', shape: [d, dQ], data: layer.wO },
      { name: `${prefix}.w_gate`, dtype: 'float32', shape: [dFf, d], data: layer.wGate },
      { name: `${prefix}.w_up`, dtype: 'float32', shape: [dFf, d], data: layer.wUp },
      { name: `${prefix}.w_down`, dtype: 'float32', shape: [d, dFf], data: layer.wDown },
    );
  }

  tensors.push(
    {
      name: 'drafter.meta',
      dtype: 'float64',
      shape: [2],
      data: new Float64Array([weights.drafter.rank, weights.drafter.alphaScale]),
    },
    {
      name: 'drafter.w_out2_draft',
      dtype: 'float32',
      shape: [V, d],
      data: weights.drafter.wOut2Draft,
    },
  );

  for (let i = 0; i < weights.drafter.layers.length; i++) {
    const dLayer = weights.drafter.layers[i];
    const prefix = `drafter.layers.${i}`;
    tensors.push(
      { name: `${prefix}.lora_q_a`, dtype: 'float32', shape: [r, d], data: dLayer.loraQ_A },
      { name: `${prefix}.lora_q_b`, dtype: 'float32', shape: [dQ, r], data: dLayer.loraQ_B },
      { name: `${prefix}.lora_v_a`, dtype: 'float32', shape: [r, d], data: dLayer.loraV_A },
      { name: `${prefix}.lora_v_b`, dtype: 'float32', shape: [dKv, r], data: dLayer.loraV_B },
    );
  }

  return tensors;
}

/**
 * Computes a deterministic, bit-exact SHA-256 hex digest over all canonical `Float32Array`
 * and `Float64Array` weight buffers in canonical order (with explicit ASCII tensor framing
 * so `export_sigma_params.mjs` and PyTorch `2.15.0` reproduce identical hashes).
 */
export function computeSigmaWeightsHash(
  weights: Omit<SigmaWeights, 'weightHash'>,
): string {
  const hasher = new Sha256Hasher();
  hasher.updateAscii(`${SIGMA_WEIGHT_DIGEST_MAGIC}scale=${weights.scale}\n`);

  const tensors = listCanonicalSigmaWeightTensors(weights);
  for (let i = 0; i < tensors.length; i++) {
    const tensor = tensors[i];
    const rawBytes = typedArrayToLittleEndianBytes(tensor.data);
    hasher.updateAscii(
      `${tensor.name}|${tensor.dtype}|${tensor.shape.join(',')}|${rawBytes.byteLength}\n`,
    );
    hasher.update(rawBytes);
  }

  return hasher.digestHex();
}

// ============================================================================
// INITIALIZATION HELPERS
// ============================================================================

export function defaultSeedForScale(scale: SigmaModelScale): number {
  return SIGMA_MINI_CONFIGS[scale].defaultSeed;
}

function initNormScale(rng: SigmaPrng, dim: number): Float32Array {
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    const v = 1.0 + 0.04 * rng.nextGaussian();
    out[i] = v < 0.85 ? 0.85 : v > 1.15 ? 1.15 : v;
  }
  return out;
}

function initContinuousAnchors(
  rng: SigmaPrng,
  vocabSize: number,
  latentDim: number,
  normEps: number,
): { readonly eRaw: Float32Array; readonly eTilde: Float32Array } {
  const eRaw = new Float32Array(vocabSize * latentDim);
  const eTilde = new Float32Array(vocabSize * latentDim);
  const dir = new Float64Array(latentDim);

  for (let v = 0; v < vocabSize; v++) {
    const base = v * latentDim;
    let sumSqDir = 0.0;
    for (let j = 0; j < latentDim; j++) {
      const g = rng.nextGaussian();
      dir[j] = g;
      sumSqDir += g * g;
    }

    const radius = 0.85 + 0.30 * rng.nextFloat64();
    if (sumSqDir > 1e-12) {
      const invNorm = radius / Math.sqrt(sumSqDir);
      for (let j = 0; j < latentDim; j++) {
        eRaw[base + j] = Math.fround(dir[j] * invNorm);
      }
    } else {
      for (let j = 0; j < latentDim; j++) {
        eRaw[base + j] = j === v % latentDim ? Math.fround(radius) : 0.0;
      }
    }

    // Exact FP32 row normalization: m / (||m||_2 + 1e-8) (`modeling:354-355`, `S9`)
    let rawSumSq = 0.0;
    for (let j = 0; j < latentDim; j++) {
      const val = eRaw[base + j];
      rawSumSq += val * val;
    }
    const denom = Math.fround(Math.fround(Math.sqrt(rawSumSq)) + normEps);
    for (let j = 0; j < latentDim; j++) {
      eTilde[base + j] = Math.fround(eRaw[base + j] / denom);
    }
  }

  return { eRaw, eTilde };
}

function initBernsteinIncrements(
  rng: SigmaPrng,
  scale: SigmaModelScale,
  degree: number,
): Float64Array {
  const minFloor = 1e-3 / degree;
  const center = scale === '3b' ? 0.48 : 0.52;
  const width = scale === '3b' ? 0.28 : 0.30;

  const raw = new Float64Array(degree);
  let rawSum = 0.0;
  for (let i = 0; i < degree; i++) {
    const u = (i + 0.5) / degree;
    const z = (u - center) / width;
    // Pure IEEE-754 algebraic bell (`+`, `-`, `*`, `/` only — zero libm `Math.exp` drift
    // across OS/V8 versions) preserving a smooth S-curve derivative with deterministic jitter.
    const bell = 0.22 + 0.78 / (1.0 + z * z);
    const jitter = 0.96 + 0.08 * rng.nextFloat64();
    const val = bell * jitter;
    raw[i] = val;
    rawSum += val;
  }

  const remainingMass = 1.0 - degree * minFloor;
  const psi = new Float64Array(degree);
  let psiSum = 0.0;
  let maxIdx = 0;
  for (let i = 0; i < degree; i++) {
    const inc = minFloor + remainingMass * (raw[i] / rawSum);
    psi[i] = inc;
    psiSum += inc;
    if (inc > psi[maxIdx]) {
      maxIdx = i;
    }
  }

  // Correct 1-2 ULP rounding drift on the peak entry so sum(psi) === 1.0 in FP64
  psi[maxIdx] += 1.0 - psiSum;
  return psi;
}

function algebraicSoftplusApproxFp64Init(x: number): number {
  // Pure IEEE-754 algebraic approximation (`+`, `-`, `*`, `/` only — zero libm `Math.log1p`/
  // `Math.exp` drift across OS/V8 versions) matching softplus(0) = ln(2) and x as x -> +inf.
  const ln2 = 0.6931471805599453;
  return x >= 0.0 ? x + ln2 / (1.0 + x) : ln2 / (1.0 - x);
}

function initLegacyMlpWeights(
  rng: SigmaPrng,
  hiddenDim: number,
): SigmaLegacyMlpWeights {
  const w1 = new Float64Array(hiddenDim);
  const b1 = new Float64Array(hiddenDim);
  const w2 = new Float64Array(hiddenDim);

  for (let j = 0; j < hiddenDim; j++) {
    // Span negative and positive raw values well within [-1, 4] (far from softplus threshold=20)
    // so both branches of softplus(W1) and 0.01 * softplus(W2) are actively exercised.
    const rawW1 = -1.0 + 5.0 * rng.nextFloat64();
    const effW1 = algebraicSoftplusApproxFp64Init(rawW1);
    const center = -0.4 + 0.8 * rng.nextFloat64();
    w1[j] = rawW1;
    b1[j] = -center * effW1;
    w2[j] = -1.0 + 3.0 * rng.nextFloat64();
  }

  return Object.freeze({
    hiddenDim,
    w1,
    b1,
    w2,
  });
}

// ============================================================================
// FULLDEPTH-NARROW WEIGHT BUILDER & CO-RESIDENT SINGLETON
// ============================================================================

/**
 * Builds deterministic `FullDepth-Narrow` weights for `C1` (`'3b'`, 26L) or `C2` (`'8b'`, 34L).
 */
export function buildSigmaWeights(
  scale: SigmaModelScale,
  seed?: number,
): SigmaWeights {
  const config = SIGMA_MINI_CONFIGS[scale];
  const resolvedSeed = (seed ?? defaultSeedForScale(scale)) >>> 0;
  const rng = createSigmaPrng(resolvedSeed);

  const N = config.numHiddenLayers;
  const d = config.hiddenSize;
  const dQ = config.qProjOutDim;
  const dKv = config.kvProjOutDim;
  const dFf = config.intermediateSize;
  const dE = config.latentDim;
  const dSin = config.sinusoidalDim;
  const V = config.vocabSize;
  const r = config.drafterLoraRank;

  // 1. Unit-sphere continuous anchors (`eRaw`, `eTilde`)
  const { eRaw, eTilde } = initContinuousAnchors(
    rng,
    V,
    dE,
    config.embeddingNormEps,
  );

  // 2. Clean Stream-1 embeddings (`embedTokens`) matched in scale to Layer-0 continuous assembly
  const embedTokens = rng.fillGaussianF32(new Float32Array(V * d), 0.75);

  // 3. Untied vocabulary readout heads (`diffusionHead`, `arHead`, `wOut2Draft`)
  //    Shared semantic subspace keeps dual-stream predictions correlated enough for non-trivial
  //    Mode C acceptance while preserving strong untied divergence for Mode D bipolar deltas.
  const headStd = 1.5 / Math.sqrt(d);
  const sharedHead = rng.fillGaussianF32(new Float32Array(V * d), headStd);
  const diffNoise = rng.fillGaussianF32(new Float32Array(V * d), headStd);
  const arNoise = rng.fillGaussianF32(new Float32Array(V * d), headStd);
  const draftPerturb = rng.fillGaussianF32(new Float32Array(V * d), headStd);

  const diffusionHead = new Float32Array(V * d);
  const arHead = new Float32Array(V * d);
  const wOut2Draft = new Float32Array(V * d);

  // Normalization factor preserving exact headStd^2 variance for wOut2Draft:
  // Var(0.65 * D + 0.45 * A + 0.30 * P) with Cov(D, A) = 0.64:
  // 0.65^2 + 0.45^2 + 2 * 0.65 * 0.45 * 0.64 + 0.30^2 = 1.0894
  const draftNormScale = 1.0 / Math.sqrt(1.0894);

  for (let i = 0; i < V * d; i++) {
    const dVal = Math.fround(0.80 * sharedHead[i] + 0.60 * diffNoise[i]);
    const aVal = Math.fround(0.80 * sharedHead[i] + 0.60 * arNoise[i]);
    diffusionHead[i] = dVal;
    arHead[i] = aVal;
    wOut2Draft[i] = Math.fround(
      (0.65 * dVal + 0.45 * aVal + 0.30 * draftPerturb[i]) * draftNormScale,
    );
  }

  // 4. Layer-0 continuous front-end projections (`aZ`, `aC`, `aT`) and terminal RMSNorm (`finalNorm`)
  const aZ = rng.fillGaussianF32(new Float32Array(d * dE), 0.6 / Math.sqrt(dE));
  const aC = rng.fillGaussianF32(new Float32Array(d * dE), 0.5 / Math.sqrt(dE));
  const aT = rng.fillGaussianF32(new Float32Array(d * dSin), 0.6 / Math.sqrt(dSin * 0.5));
  const finalNorm = initNormScale(rng, d);

  // 5. Physical transformer stack (`1..N_L`) with residual-depth scaling (`1 / sqrt(2 * N_L)`)
  const resScale = 1.0 / Math.sqrt(2.0 * N);
  const inProjStd = 1.0 / Math.sqrt(d);
  const oProjStd = (1.25 * resScale) / Math.sqrt(dQ);
  const downProjStd = (1.25 * resScale) / Math.sqrt(dFf);

  const layers: SigmaLayerWeights[] = new Array<SigmaLayerWeights>(N);
  for (let i = 0; i < N; i++) {
    layers[i] = Object.freeze({
      layerIndex: i + 1,
      norm1: initNormScale(rng, d),
      norm2: initNormScale(rng, d),
      wQ: rng.fillGaussianF32(new Float32Array(dQ * d), inProjStd),
      wK: rng.fillGaussianF32(new Float32Array(dKv * d), inProjStd),
      wV: rng.fillGaussianF32(new Float32Array(dKv * d), inProjStd),
      wO: rng.fillGaussianF32(new Float32Array(d * dQ), oProjStd),
      wGate: rng.fillGaussianF32(new Float32Array(dFf * d), inProjStd),
      wUp: rng.fillGaussianF32(new Float32Array(dFf * d), inProjStd),
      wDown: rng.fillGaussianF32(new Float32Array(d * dFf), downProjStd),
    });
  }

  // 6. Paper Mode C trained drafter adapter (Pass-1-only Q,V LoRA with non-zero B + wOut2Draft)
  const loraAStd = 0.5 / Math.sqrt(d);
  const loraBStd = 0.35 / Math.sqrt(r);
  const drafterLayers: SigmaDrafterLayerLora[] = new Array<SigmaDrafterLayerLora>(N);
  for (let i = 0; i < N; i++) {
    drafterLayers[i] = Object.freeze({
      layerIndex: i + 1,
      loraQ_A: rng.fillGaussianF32(new Float32Array(r * d), loraAStd),
      loraQ_B: rng.fillGaussianF32(new Float32Array(dQ * r), loraBStd),
      loraV_A: rng.fillGaussianF32(new Float32Array(r * d), loraAStd),
      loraV_B: rng.fillGaussianF32(new Float32Array(dKv * r), loraBStd),
    });
  }
  const drafter: SigmaDrafterAdapter = Object.freeze({
    rank: r,
    alphaScale: 1.0,
    layers: Object.freeze(drafterLayers),
    wOut2Draft,
  });

  // 7. Monotonic schedules (`P_B = 32` Bernstein simplex + C-4 `gammaBounds` + legacy 1024-MLP)
  const bernsteinIncrements = initBernsteinIncrements(rng, scale, config.bernsteinDegree);
  const preset =
    scale === '3b'
      ? SIGMA_SCHEDULE_PRESETS.ms_susreg_3b
      : SIGMA_SCHEDULE_PRESETS.ms_susreg_8b;
  const gammaBounds: readonly [number, number] = Object.freeze([
    preset.gammaMin,
    preset.gammaMax,
  ] as const);
  const legacyMlp = initLegacyMlpWeights(rng, config.legacyMlpHiddenDim);

  const unsignedWeights: Omit<SigmaWeights, 'weightHash'> = {
    scale,
    config,
    seed: resolvedSeed,
    embedTokens,
    diffusionHead,
    arHead,
    finalNorm,
    layers: Object.freeze(layers),
    eRaw,
    eTilde,
    aZ,
    aC,
    aT,
    bernsteinIncrements,
    gammaBounds,
    legacyMlp,
    drafter,
  };

  const weightHash = computeSigmaWeightsHash(unsignedWeights);
  return Object.freeze({
    ...unsignedWeights,
    weightHash,
  });
}

/**
 * Builds co-resident C1 (`3b`, 26L) and C2 (`8b`, 34L) miniature weights for zero-reallocation
 * `3B <-> 8B` switching inside the `12.00 MiB` browser session RAM cap.
 */
export function buildCoResidentSigmaWeights(
  seed3b?: number,
  seed8b?: number,
): SigmaCoResidentWeights {
  return Object.freeze({
    c1: buildSigmaWeights('3b', seed3b),
    c2: buildSigmaWeights('8b', seed8b),
  });
}

let cachedDefaultCoResidentWeights: SigmaCoResidentWeights | null = null;

/**
 * Lazily constructs and caches the default co-resident C1 + C2 weights singleton.
 */
export function getDefaultCoResidentSigmaWeights(): SigmaCoResidentWeights {
  if (cachedDefaultCoResidentWeights === null) {
    cachedDefaultCoResidentWeights = buildCoResidentSigmaWeights();
  }
  return cachedDefaultCoResidentWeights;
}

// ============================================================================
// EXACT BYTE ACCOUNTING (`Set<ArrayBufferLike>`)
// ============================================================================

/**
 * Measures exact unique backing `ArrayBufferLike` bytes occupied by a `SigmaWeights` instance
 * using `Set<ArrayBufferLike>` deduplication (matching Audit §10.4 RAM auditor).
 */
export function measureWeightsBytes(weights: SigmaWeights): number {
  const buffers = new Set<ArrayBufferLike>();

  const track = (arr: ArrayBufferView): void => {
    buffers.add(arr.buffer);
  };

  track(weights.embedTokens);
  track(weights.diffusionHead);
  track(weights.arHead);
  track(weights.finalNorm);
  track(weights.eRaw);
  track(weights.eTilde);
  track(weights.aZ);
  track(weights.aC);
  track(weights.aT);
  track(weights.bernsteinIncrements);
  track(weights.legacyMlp.w1);
  track(weights.legacyMlp.b1);
  track(weights.legacyMlp.w2);
  track(weights.drafter.wOut2Draft);

  for (let i = 0; i < weights.layers.length; i++) {
    const layer = weights.layers[i];
    track(layer.norm1);
    track(layer.norm2);
    track(layer.wQ);
    track(layer.wK);
    track(layer.wV);
    track(layer.wO);
    track(layer.wGate);
    track(layer.wUp);
    track(layer.wDown);
  }

  for (let i = 0; i < weights.drafter.layers.length; i++) {
    const dLayer = weights.drafter.layers[i];
    track(dLayer.loraQ_A);
    track(dLayer.loraQ_B);
    track(dLayer.loraV_A);
    track(dLayer.loraV_B);
  }

  let totalBytes = 0;
  for (const buf of buffers) {
    totalBytes += buf.byteLength;
  }
  return totalBytes;
}
