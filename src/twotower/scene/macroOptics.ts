import type { HybridModelParameters } from '../../math/hybridFlow';
import type { GqaLayerKvCache } from '../../math/cacheContracts';
import { createRg32fAtlas } from '../../scene/atlasPacker';
import type { TwoTowerSessionViewState } from './provenance';

/** Light transfer for a measured vector. The zero vector is dark. */
function rmsLight(values: Float32Array | undefined, exposure = 1): number {
  if (!values?.length) return 0;
  let sum = 0;
  for (const x of values) if (Number.isFinite(x)) sum += x * x;
  return 1 - Math.exp(-exposure * Math.sqrt(sum / values.length));
}

// The cache is padded to maxTokens. The conditioning beam reads only the
// populated prefix, excluding the final token in Mock-AR.
function prefixLight(cache: GqaLayerKvCache, tokens: number): number {
  const { nKv, dHead, maxTokens, K, V } = cache;
  if (!tokens) return 0;
  let energy = 0;
  for (let i = 0; i < nKv * dHead; i++) {
    for (let t = 0; t < tokens; t++) {
      const offset = i * maxTokens + t;
      energy += K[offset] ** 2 + V[offset] ** 2;
    }
  }
  return 1 - Math.exp(-Math.sqrt(energy / (2 * nKv * dHead * tokens)));
}

// The three mixer types all project from eight miniature residual channels.
// Reduce each column independently. Cache only the summaries, so inspecting
// a bay doesn't rematerialize every weight in a model with a small LRU.
const weights = new WeakMap<HybridModelParameters, Float32Array[]>();
function channelEnergies(model: HybridModelParameters): Float32Array[] {
  const existing = weights.get(model);
  if (existing) return existing;
  const { d, pattern } = model.config;
  const rows = Array.from(pattern, (_, i) => {
    const w = model.getBayWeights(i + 1);
    const matrix = w.kind === 'M' ? w.W_in : w.kind === '*' ? w.W_Q : w.W_router;
    const row = new Float32Array(d);
    for (let j = 0; j < matrix.length; j++) row[j % d] += matrix[j] ** 2;
    for (let c = 0; c < d; c++) row[c] = Math.sqrt(row[c] * d / matrix.length);
    return row;
  });
  weights.set(model, rows);
  return rows;
}

/** No forward pass or trace reconstruction. Use the displayed record's
 * persistent boundary state and the Denoiser's detached residual checkpoints. */
export function macroOptics(view: TwoTowerSessionViewState) {
  const { contextModel, denoiserModel, timeConditioning } = view.model;
  const { d, pattern } = contextModel.config;
  const ctx = channelEnergies(contextModel);
  const den = channelEnergies(denoiserModel);
  const { pass, conditioning } = view.denoiserLookup;
  const state = view.snapshotIntegrity.valid ? view.contextSnapshot.ctxState : undefined;
  const atlas = createRg32fAtlas(d, pattern.length * 2);
  const bays = ctx.map((channels, i) => {
    const id = i + 1;
    const cache = state?.gqaCaches.get(id);
    const boundary = state?.mambaStates.get(id);
    // A prior Denoiser pass may have read a different boundary. Keep the
    // persistent tower on the selected record, and light its links from the
    // exact detached prefix and Mamba seeds that crossed into the Denoiser.
    const mock = view.modeAtRecord === 'mock_ar';
    const source = conditioning?.mambaSeedStates.get(id)
      ?? (mock && state ? view.contextSnapshot.mambaS2.get(id) : boundary);
    const prefix = conditioning?.gqaPrefixCaches.get(id);
    const conv = rmsLight(boundary?.convState, 2);
    const ssm = rmsLight(boundary?.ssmState, 10);
    const kv = cache ? prefixLight(cache, cache.seqLen) : 0;
    const projection = rmsLight(channels, 3);
    const residual = pass?.residualStreams[id];
    const context = boundary ? (conv + ssm + projection) / 3 : cache ? (kv + projection) / 2 : projection;
    const denoiser = residual ? rmsLight(residual, 0.55) : rmsLight(den[i], 3);
    const modulation = rmsLight(timeConditioning.scaleShiftTables[i], 3);
    // Faces encode projection RMS per input channel, or actual per-channel
    // residual RMS over block tokens when a denoising pass exists.
    for (let c = 0; c < d; c++) {
      atlas.setTexel(c, i, channels[c]);
      const value = pass && residual
        ? rmsLight(residual.subarray(c * pass.blockSize, (c + 1) * pass.blockSize), 0.55)
        : den[i][c];
      atlas.setTexel(c, pattern.length + i, value);
    }
    return {
      context, denoiser, modulation, conv, ssm, cache,
      convLink: source === boundary ? conv : rmsLight(source?.convState, 2),
      ssmLink: source === boundary ? ssm : rmsLight(source?.ssmState, 10),
      kvLink: prefix ? prefixLight(prefix, prefix.seqLen)
        : mock && cache ? prefixLight(cache, Math.max(0, cache.seqLen - 1)) : kv,
    };
  });
  return {
    bays, atlas,
    embedding: [rmsLight(contextModel.W_embed), rmsLight(pass?.residualStreams[0] ?? denoiserModel.W_embed)],
    output: [state ? rmsLight(view.contextSnapshot.arLogits) : 0, rmsLight(pass?.logits ?? denoiserModel.W_lm_head)],
    timestep: view.modeAtRecord === 'mask_diffusion' ? rmsLight(pass?.tEmb ?? timeConditioning.tBlockWeight, 3) : 0,
    row: (bay: number, denoiser: boolean) => ({
      texRect: atlas.makeRect(0, bay - 1 + (denoiser ? pattern.length : 0), d, 1),
      valueScale: denoiser && pass ? 1 : 1.8,
    }),
  };
}
