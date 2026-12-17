#!/usr/bin/env node
/**
 * Exports all canonical binary Float32/Float64 weights and fixture inputs for
 * NVIDIA Nemotron-Labs-Sigma (3B / 8B) `FullDepth-Narrow` (`C1` 26L & `C2` 34L),
 * plus isolated `A-62` (2L `d=24, d_ff=48`), `A-10` (`V=1,920`, `30x64`),
 * `A-77` (16-state coupled chain), and `A-68` (initial constellation + slices)
 * along with `sigma_manifest.json` containing exact shapes, byte offsets, dtypes,
 * per-tensor SHA-256 digests, and exact `SIGMA-MINI-V1\n` framed `weightHash`
 * matching pure-TS `computeSigmaWeightsHash` bit-for-bit.
 *
 * Exports into `[outputDir]` (default `/tmp/glassweights-sigma-ref`):
 *   - `sigma_c1_weights.bin`
 *   - `sigma_c2_weights.bin`
 *   - `sigma_a62_weights.bin`
 *   - `sigma_a10_weights.bin`
 *   - `sigma_a77_weights.bin`
 *   - `sigma_a68_inputs.bin`
 *   - `sigma_manifest.json`
 *
 * Usage:
 *   node scripts/reference/export_sigma_params.mjs [outputDir]
 */

import { createHash } from 'node:crypto';
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createServer } from 'vite';

const outDir = resolve(process.argv[2] ?? '/tmp/glassweights-sigma-ref');
mkdirSync(outDir, { recursive: true });

const A68_EXPORT_CONFIG = {
  de: 16,
  vocabCount: 24,
  numSlices: 32,
  seed: 0x0a681624,
  steps: 5,
  lr: 0.08,
  repulsionRadius: 1.28,
};

function encodeTypedArrayLE(data, dtype, label) {
  if (dtype === 'float32') {
    const buf = Buffer.allocUnsafe(data.length * 4);
    for (let i = 0; i < data.length; i += 1) {
      const val = data[i];
      if (!Number.isFinite(val)) {
        throw new RangeError(`Non-finite float32 weight (${String(val)}) in ${label}[${i}]`);
      }
      buf.writeFloatLE(val, i * 4);
    }
    return buf;
  }
  if (dtype === 'float64') {
    const buf = Buffer.allocUnsafe(data.length * 8);
    for (let i = 0; i < data.length; i += 1) {
      const val = data[i];
      if (!Number.isFinite(val)) {
        throw new RangeError(`Non-finite float64 weight (${String(val)}) in ${label}[${i}]`);
      }
      buf.writeDoubleLE(val, i * 8);
    }
    return buf;
  }
  throw new RangeError(`Unsupported dtype "${String(dtype)}" for ${label}`);
}

function alignUp8(offset) {
  return (offset + 7) & ~7;
}

/**
 * Packs a list of `{ name, dtype, shape, data }` tensors into an 8-byte aligned
 * binary file with exact per-tensor byte offsets, byte lengths, and SHA-256 digests.
 */
function packTensorBundle(fileName, tensorEntries, framingHeader = null) {
  const encodedList = [];
  let totalBytes = 0;
  let totalElements = 0;
  let unalignedPayloadBytes = 0;

  for (const entry of tensorEntries) {
    let expectedElems = 1;
    for (const dim of entry.shape) {
      expectedElems *= dim;
    }
    if (expectedElems !== entry.data.length) {
      throw new Error(
        `Shape/length mismatch on ${entry.name}: shape=[${entry.shape.join(',')}] (${expectedElems}) vs data.length=${entry.data.length}`,
      );
    }
    const rawBuf = encodeTypedArrayLE(entry.data, entry.dtype, entry.name);
    const byteOffset = alignUp8(totalBytes);
    totalBytes = byteOffset + rawBuf.byteLength;
    totalElements += entry.data.length;
    unalignedPayloadBytes += rawBuf.byteLength;
    encodedList.push({
      name: entry.name,
      dtype: entry.dtype,
      shape: Array.from(entry.shape),
      byteOffset,
      byteLength: rawBuf.byteLength,
      length: entry.data.length,
      rawBuf,
    });
  }

  const binBuf = Buffer.alloc(totalBytes, 0);
  const framedHasher = framingHeader !== null ? createHash('sha256') : null;
  if (framedHasher !== null) {
    framedHasher.update(Buffer.from(framingHeader, 'ascii'));
  }

  const manifestTensors = [];
  for (const item of encodedList) {
    item.rawBuf.copy(binBuf, item.byteOffset);
    const tensorSha256 = createHash('sha256').update(item.rawBuf).digest('hex');

    if (framedHasher !== null) {
      const frameLine = `${item.name}|${item.dtype}|${item.shape.join(',')}|${item.byteLength}\n`;
      framedHasher.update(Buffer.from(frameLine, 'ascii'));
      framedHasher.update(item.rawBuf);
    }

    manifestTensors.push({
      name: item.name,
      dtype: item.dtype,
      shape: item.shape,
      byteOffset: item.byteOffset,
      byteLength: item.byteLength,
      length: item.length,
      sha256: tensorSha256,
    });
  }

  const filePath = resolve(outDir, fileName);
  writeFileSync(filePath, binBuf);
  const fileSha256 = createHash('sha256').update(binBuf).digest('hex');
  const framedDigest = framedHasher !== null ? framedHasher.digest('hex') : null;

  return {
    file: fileName,
    filePath,
    fileSha256,
    fileBytes: binBuf.byteLength,
    payloadBytes: unalignedPayloadBytes,
    tensorCount: manifestTensors.length,
    totalElements,
    framedDigest,
    tensors: manifestTensors,
  };
}

function buildA68Inputs(prngMod, cfg) {
  const { de, vocabCount, numSlices, seed } = cfg;
  const resolvedSeed = seed >>> 0;

  // Deterministic input constellation on S^{de-1} matching `runA68PackingProbe` input seed
  const initRng = prngMod.createSigmaPrng(
    prngMod.deriveSigmaSeed(resolvedSeed, 'A68_INIT', de, vocabCount),
  );
  const initialPoints = new Float64Array(vocabCount * de);
  const activeRank = Math.min(3, de);
  for (let v = 0; v < vocabCount; v += 1) {
    const base = v * de;
    let sumSq = 0.0;
    for (let k = 0; k < de; k += 1) {
      const scale = k === 0 ? 1.6 : k < activeRank ? 0.55 : 0.08;
      const val = (k === 0 ? 1.1 : 0.0) + scale * initRng.nextGaussian();
      initialPoints[base + k] = val;
      sumSq += val * val;
    }
    const norm = Math.sqrt(sumSq);
    const invNorm = norm > 1e-12 ? 1.0 / norm : 1.0;
    for (let k = 0; k < de; k += 1) {
      initialPoints[base + k] *= invNorm;
    }
  }

  // Deterministic unit slice directions on S^{de-1} matching `runA68PackingProbe` slice seed
  const sliceRng = prngMod.createSigmaPrng(
    prngMod.deriveSigmaSeed(resolvedSeed, 'A68_SLICES', de, numSlices),
  );
  const slices = new Float64Array(numSlices * de);
  for (let m = 0; m < numSlices; m += 1) {
    const base = m * de;
    let sumSq = 0.0;
    for (let k = 0; k < de; k += 1) {
      const val = sliceRng.nextGaussian();
      slices[base + k] = val;
      sumSq += val * val;
    }
    const norm = Math.sqrt(sumSq);
    const invNorm = norm > 1e-12 ? 1.0 / norm : 1.0;
    for (let k = 0; k < de; k += 1) {
      slices[base + k] *= invNorm;
    }
  }

  return { initialPoints, slices };
}

const server = await createServer({
  logLevel: 'silent',
  server: { middlewareMode: true },
});

try {
  const paramsMod = await server.ssrLoadModule('/src/sigma/parameters.ts');
  const fixturesMod = await server.ssrLoadModule('/src/sigma/fixtures.ts');
  const specMod = await server.ssrLoadModule('/src/sigma/spec.ts');
  const prngMod = await server.ssrLoadModule('/src/sigma/prng.ts');

  const {
    getDefaultCoResidentSigmaWeights,
    listCanonicalSigmaWeightTensors,
    computeSigmaWeightsHash,
    measureWeightsBytes,
  } = paramsMod;

  const {
    buildA62FixtureParams,
    buildA10LargeVocabFixture,
    createA77ChainModel,
    runA68PackingProbe,
  } = fixturesMod;

  const {
    SIGMA_WEIGHT_DIGEST_MAGIC,
    SIGMA_SCHEDULE_PRESETS,
    SIGMA_PROD_CONFIGS,
  } = specMod;

  // 1. Export co-resident C1 (3B, 26L) and C2 (8B, 34L) FullDepth-Narrow weights
  const coResident = getDefaultCoResidentSigmaWeights();
  const c1 = coResident.c1;
  const c2 = coResident.c2;

  const exportScaleModel = (weights, fileName) => {
    const tensors = listCanonicalSigmaWeightTensors(weights);
    const framingHeader = `${SIGMA_WEIGHT_DIGEST_MAGIC}scale=${weights.scale}\n`;
    const bundle = packTensorBundle(fileName, tensors, framingHeader);
    const tsRecomputedHash = computeSigmaWeightsHash(weights);
    if (bundle.framedDigest !== weights.weightHash || bundle.framedDigest !== tsRecomputedHash) {
      throw new Error(
        `SHA-256 weightHash mismatch on ${weights.scale}: ` +
          `node=${bundle.framedDigest}, weights.weightHash=${weights.weightHash}, recomputed=${tsRecomputedHash}`,
      );
    }
    return {
      scale: weights.scale,
      configId: weights.config.configId,
      seed: weights.seed,
      weightHash: weights.weightHash,
      uniqueArrayBufferBytes: measureWeightsBytes(weights),
      config: { ...weights.config },
      gammaBounds: [weights.gammaBounds[0], weights.gammaBounds[1]],
      drafter: {
        rank: weights.drafter.rank,
        alphaScale: weights.drafter.alphaScale,
      },
      ...bundle,
    };
  };

  const c1Manifest = exportScaleModel(c1, 'sigma_c1_weights.bin');
  const c2Manifest = exportScaleModel(c2, 'sigma_c2_weights.bin');

  // 2. Export A-62 isolated 2-layer BF16 tie-flip fixture params (d=24, d_ff=48)
  const a62 = buildA62FixtureParams();
  const a62Tensors = [
    { name: 'input_token', dtype: 'float32', shape: [a62.hiddenSize], data: a62.inputToken },
    {
      name: 'batch_input',
      dtype: 'float32',
      shape: [a62.blockSize, a62.hiddenSize],
      data: a62.batchInput,
    },
    {
      name: 'layers.0.w_up',
      dtype: 'float32',
      shape: [a62.intermediateSize, a62.hiddenSize],
      data: a62.layers[0].wUp,
    },
    {
      name: 'layers.0.w_gate',
      dtype: 'float32',
      shape: [a62.intermediateSize, a62.hiddenSize],
      data: a62.layers[0].wGate,
    },
    {
      name: 'layers.0.w_down',
      dtype: 'float32',
      shape: [a62.hiddenSize, a62.intermediateSize],
      data: a62.layers[0].wDown,
    },
    {
      name: 'layers.1.w_up',
      dtype: 'float32',
      shape: [a62.intermediateSize, a62.hiddenSize],
      data: a62.layers[1].wUp,
    },
    {
      name: 'layers.1.w_gate',
      dtype: 'float32',
      shape: [a62.intermediateSize, a62.hiddenSize],
      data: a62.layers[1].wGate,
    },
    {
      name: 'layers.1.w_down',
      dtype: 'float32',
      shape: [a62.hiddenSize, a62.intermediateSize],
      data: a62.layers[1].wDown,
    },
    {
      name: 'w_head',
      dtype: 'float32',
      shape: [a62.vocabSize, a62.hiddenSize],
      data: a62.wHead,
    },
  ];
  const a62Bundle = packTensorBundle('sigma_a62_weights.bin', a62Tensors);
  const a62Manifest = {
    seed: a62.seed,
    numLayers: a62.numLayers,
    hiddenSize: a62.hiddenSize,
    intermediateSize: a62.intermediateSize,
    blockSize: a62.blockSize,
    vocabSize: a62.vocabSize,
    splitKWays: a62.splitKWays,
    midpointOffset: a62.midpointOffset,
    offsetUlps: a62.offsetUlps,
    bf16HalfUlpMidpoint: a62.bf16HalfUlpMidpoint,
    ...a62Bundle,
  };

  // 3. Export A-10 V=1,920 (30x64) large-vocab tiling fixture params
  const a10 = buildA10LargeVocabFixture();
  const a10Tensors = [
    {
      name: 'hidden',
      dtype: 'float32',
      shape: [a10.seqLen, a10.hiddenSize],
      data: a10.hidden,
    },
    {
      name: 'diffusion_head',
      dtype: 'float32',
      shape: [a10.vocabSize, a10.hiddenSize],
      data: a10.diffusionHead,
    },
    {
      name: 'e_tilde',
      dtype: 'float32',
      shape: [a10.vocabSize, a10.latentDim],
      data: a10.eTilde,
    },
    {
      name: 'z_t',
      dtype: 'float64',
      shape: [a10.seqLen, a10.latentDim],
      data: a10.zT,
    },
  ];
  const a10Bundle = packTensorBundle('sigma_a10_weights.bin', a10Tensors);
  const a10Manifest = {
    seed: a10.seed,
    vocabSize: a10.vocabSize,
    hiddenSize: a10.hiddenSize,
    latentDim: a10.latentDim,
    seqLen: a10.seqLen,
    tileSize: a10.tileSize,
    tileCount: a10.tileCount,
    gamma: a10.gamma,
    alphaT: a10.alphaT,
    sigmaT: a10.sigmaT,
    ...a10Bundle,
  };

  // 4. Export A-77 coupled-factor chain model parameters (derived from C1 eTilde)
  const a77 = createA77ChainModel(c1.eTilde);
  const a77Tensors = [
    {
      name: 'anchors',
      dtype: 'float64',
      shape: [a77.vocabSize, a77.latentDim],
      data: a77.anchors,
    },
    {
      name: 'log_pi',
      dtype: 'float64',
      shape: [a77.vocabSize],
      data: a77.logPi,
    },
    {
      name: 'log_trans',
      dtype: 'float64',
      shape: [a77.vocabSize, a77.vocabSize],
      data: a77.logTrans,
    },
  ];
  const a77Bundle = packTensorBundle('sigma_a77_weights.bin', a77Tensors);
  const a77Manifest = {
    seed: a77.seed,
    vocabSize: a77.vocabSize,
    blockSize: a77.blockSize,
    latentDim: a77.latentDim,
    vocabTokenIds: Array.from(a77.vocabTokenIds),
    ...a77Bundle,
  };

  // 5. Export A-68 deterministic inputs (initial constellation + unit slices)
  const a68Inputs = buildA68Inputs(prngMod, A68_EXPORT_CONFIG);
  // Sanity-check initialPoints matches runA68PackingProbe bit-for-bit
  const a68Verify = runA68PackingProbe({
    de: A68_EXPORT_CONFIG.de,
    vocabCount: A68_EXPORT_CONFIG.vocabCount,
    regKind: 'zero_reg',
    steps: 1,
    lr: A68_EXPORT_CONFIG.lr,
    seed: A68_EXPORT_CONFIG.seed,
    numSlices: A68_EXPORT_CONFIG.numSlices,
    repulsionRadius: A68_EXPORT_CONFIG.repulsionRadius,
  });
  for (let i = 0; i < a68Inputs.initialPoints.length; i += 1) {
    if (a68Inputs.initialPoints[i] !== a68Verify.initialPoints[i]) {
      throw new Error(`A-68 initialPoints mismatch at index ${i}`);
    }
  }
  const a68Tensors = [
    {
      name: 'initial_points',
      dtype: 'float64',
      shape: [A68_EXPORT_CONFIG.vocabCount, A68_EXPORT_CONFIG.de],
      data: a68Inputs.initialPoints,
    },
    {
      name: 'slices',
      dtype: 'float64',
      shape: [A68_EXPORT_CONFIG.numSlices, A68_EXPORT_CONFIG.de],
      data: a68Inputs.slices,
    },
  ];
  const a68Bundle = packTensorBundle('sigma_a68_inputs.bin', a68Tensors);
  const a68Manifest = {
    ...A68_EXPORT_CONFIG,
    ...a68Bundle,
  };

  // Inputs for verify_sigma_hf_contract.py. Keep these out of Cat 10 and the
  // parity fixture: they exercise versioned upstream implementations directly.
  const fw = await server.ssrLoadModule('/src/sigma/forward.ts');
  const { buildSigmaAttentionMask } = await server.ssrLoadModule('/src/sigma/attention.ts');
  const prompt = [10, 11, 12, 13];
  const noise = Array.from({ length: 3 }, (_, j) =>
    Array.from({ length: 128 }, (_, i) => Math.sin(i * 1.7 + j * 5.3)));
  function execution(weights) {
    const kvCache = fw.createKvCacheSlab(weights);
    fw.encodeCleanTokensToKvCache(prompt, kvCache, weights);
    const [initialZ, ...stepNoises] = noise.map(row => Float64Array.from(row));
    const dmd = fw.runModeAPrimeWindow({ weights, kvCache, initialZ, stepNoises,
      policy: specMod.SIGMA_POLICY_HF_DECEMBER });
    const positions = Int32Array.of(16383, 16384);
    const mask = buildSigmaAttentionMask({ kind: 'M2', cachedPrefixLen: 0, blockSize: 2 });
    const long = fw.runBackboneForward({ weights, positionIds: positions, mask,
      inputHidden: weights.embedTokens.slice(0, 2 * weights.config.hiddenSize) });
    return { greedy: [...fw.runModeBSequence(prompt, 3, weights).generatedTokenIds],
      dmd: [...dmd.committedTokenIds], long: [...long.finalHidden] };
  }
  const contract = {
    november: specMod.SIGMA_CHECKPOINT_INVENTORY,
    december: specMod.SIGMA_DECEMBER_INVENTORY,
    prompt, noise, c1: execution(c1), c2: execution(c2),
  };
  writeFileSync(resolve(outDir, 'sigma_hf_contract.json'), JSON.stringify(contract, null, 2));

  const manifest = {
    schemaVersion: 'sigma-params-export-v1',
    format: SIGMA_WEIGHT_DIGEST_MAGIC,
    endianness: 'little',
    outputDir: outDir,
    schedulePresets: {
      ms_susreg_3b: [...SIGMA_SCHEDULE_PRESETS.ms_susreg_3b.gammaBounds],
      ms_susreg_8b: [...SIGMA_SCHEDULE_PRESETS.ms_susreg_8b.gammaBounds],
      sigma_unreg_3b: [...SIGMA_SCHEDULE_PRESETS.sigma_unreg_3b.gammaBounds],
      hf_bug_a_fallback: [...SIGMA_SCHEDULE_PRESETS.hf_bug_a_fallback.gammaBounds],
    },
    prodConfigs: {
      '3b': {
        numHiddenLayers: SIGMA_PROD_CONFIGS['3b'].numHiddenLayers,
        hiddenSize: SIGMA_PROD_CONFIGS['3b'].hiddenSize,
        intermediateSize: SIGMA_PROD_CONFIGS['3b'].intermediateSize,
        headDim: SIGMA_PROD_CONFIGS['3b'].headDim,
        qProjOutDim: SIGMA_PROD_CONFIGS['3b'].qProjOutDim,
        kvProjOutDim: SIGMA_PROD_CONFIGS['3b'].kvProjOutDim,
        ropeTheta: SIGMA_PROD_CONFIGS['3b'].ropeTheta,
        originalMaxPositionEmbeddings: SIGMA_PROD_CONFIGS['3b'].originalMaxPositionEmbeddings,
        baseMaxPositionEmbeddings: SIGMA_PROD_CONFIGS['3b'].baseMaxPositionEmbeddings,
        instructMaxPositionEmbeddings: SIGMA_PROD_CONFIGS['3b'].instructMaxPositionEmbeddings,
        yarnNominalFactor: SIGMA_PROD_CONFIGS['3b'].yarnNominalFactor,
        yarnBetaFast: SIGMA_PROD_CONFIGS['3b'].yarnBetaFast,
        yarnBetaSlow: SIGMA_PROD_CONFIGS['3b'].yarnBetaSlow,
        yarnMscale: SIGMA_PROD_CONFIGS['3b'].yarnMscale,
        yarnMscaleAllDim: SIGMA_PROD_CONFIGS['3b'].yarnMscaleAllDim,
        llama4ScalingBeta: SIGMA_PROD_CONFIGS['3b'].llama4ScalingBeta,
      },
      '8b': {
        numHiddenLayers: SIGMA_PROD_CONFIGS['8b'].numHiddenLayers,
        hiddenSize: SIGMA_PROD_CONFIGS['8b'].hiddenSize,
        intermediateSize: SIGMA_PROD_CONFIGS['8b'].intermediateSize,
        headDim: SIGMA_PROD_CONFIGS['8b'].headDim,
        qProjOutDim: SIGMA_PROD_CONFIGS['8b'].qProjOutDim,
        kvProjOutDim: SIGMA_PROD_CONFIGS['8b'].kvProjOutDim,
        ropeTheta: SIGMA_PROD_CONFIGS['8b'].ropeTheta,
        originalMaxPositionEmbeddings: SIGMA_PROD_CONFIGS['8b'].originalMaxPositionEmbeddings,
        baseMaxPositionEmbeddings: SIGMA_PROD_CONFIGS['8b'].baseMaxPositionEmbeddings,
        instructMaxPositionEmbeddings: SIGMA_PROD_CONFIGS['8b'].instructMaxPositionEmbeddings,
        yarnNominalFactor: SIGMA_PROD_CONFIGS['8b'].yarnNominalFactor,
        yarnBetaFast: SIGMA_PROD_CONFIGS['8b'].yarnBetaFast,
        yarnBetaSlow: SIGMA_PROD_CONFIGS['8b'].yarnBetaSlow,
        yarnMscale: SIGMA_PROD_CONFIGS['8b'].yarnMscale,
        yarnMscaleAllDim: SIGMA_PROD_CONFIGS['8b'].yarnMscaleAllDim,
        llama4ScalingBeta: SIGMA_PROD_CONFIGS['8b'].llama4ScalingBeta,
      },
    },
    c1: c1Manifest,
    c2: c2Manifest,
    a62: a62Manifest,
    a10: a10Manifest,
    a77: a77Manifest,
    a68: a68Manifest,
  };

  const manifestPath = resolve(outDir, 'sigma_manifest.json');
  writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf-8');

  console.log(
    JSON.stringify(
      {
        status: 'ok',
        manifestPath,
        c1: {
          tensors: c1Manifest.tensorCount,
          bytes: c1Manifest.fileBytes,
          weightHash: c1Manifest.weightHash,
        },
        c2: {
          tensors: c2Manifest.tensorCount,
          bytes: c2Manifest.fileBytes,
          weightHash: c2Manifest.weightHash,
        },
        a62: { tensors: a62Manifest.tensorCount, bytes: a62Manifest.fileBytes },
        a10: { tensors: a10Manifest.tensorCount, bytes: a10Manifest.fileBytes },
        a77: { tensors: a77Manifest.tensorCount, bytes: a77Manifest.fileBytes },
        a68: { tensors: a68Manifest.tensorCount, bytes: a68Manifest.fileBytes },
      },
      null,
      2,
    ),
  );
} finally {
  await server.close();
}
