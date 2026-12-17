import { expect, it } from 'vitest';
import {
  buildTransientKvWorkspace, cloneDoryKvCache, createDoryKvCache, createDoryPrng,
  createDorySession, getDefaultDoryModelParameters, logitsToSamplingProbsFloat64,
  prefillDorySelfSpec, runDoryForwardChunk, runDoryInputPrelude, runDoryRecurrentPass,
  runDorySelfSpecCycle, sampleCategoricalFloat64, type DoryKvCache,
} from '../src/dory';

const params = getDefaultDoryModelParameters();
const promptTokens = [1, 10, 4, 18, 9, 11, 12, 13];
const initialBranch = { promptTokens, prefillChunkSizes: [4, 4], sampling: { temperature: 0 } };

function faultAt(stage: number, occurrence: number) {
  let count = 0;
  const layers = new Proxy([...params.layers], {
    get(target, key) {
      if (key === String(stage) && ++count === occurrence) throw new Error('test interruption');
      return Reflect.get(target, key);
    },
  });
  return { ...params, layers };
}

function compareCache(a: DoryKvCache, b: DoryKvCache) {
  expect(a.chunkSizes).toEqual(b.chunkSizes);
  expect(a.committedLen).toBe(b.committedLen);
  a.allBanks.forEach((bank, i) => {
    const ref = b.allBanks[i];
    expect(bank.logicalLen).toBe(ref.logicalLen);
    for (const field of ['k', 'v', 'absPosTag', 'writerLoopTag'] as const) {
      expect(Buffer.from(bank[field].buffer).equals(Buffer.from(ref[field].buffer))).toBe(true);
    }
  });
}

it('B3: stages full prefill/reset and protects public record slabs and branch IDs', () => {
  let reads = -10000;
  const guarded = { ...params, get embeddings() {
    if (++reads === 3) throw new Error('test interruption');
    return params.embeddings;
  }};
  const s = createDorySession({ initialBranch, params: guarded });
  const before = s.getSnapshot();
  reads = -31; // first chunk = 32 embedding reads, then interrupt the second
  expect(() => s.startBranch(initialBranch)).toThrow('test interruption');
  expect(s.getSnapshot()).toEqual(before);
  for (const bad of [{ promptTokens: [999] }, { ...initialBranch, prefillChunkSizes: [2] }]) {
    expect(() => s.reset(bad)).toThrow();
    expect(s.getSnapshot()).toEqual(before);
  }
  const rec = s.getActiveRecord()!;
  for (const r of [s.getActiveRecord()!, s.getRecord(rec.recordId)!, s.listBranchRecords('b0')[1]]) {
    r.committedSequence[0] = 55;
    r.lastTokenLoopEntryStates[0][0] = 123;
    expect(s.getActiveRecord()).toEqual(rec);
  }
  expect(s.startBranch(initialBranch)).toMatchObject({ branchId: 'b1', recordId: 'r3' });
});

it('B3: refilters only absent pending tokens, preserving the source and EOS retries', () => {
  const s = createDorySession({ initialBranch });
  const r = s.getRecord('r0')!;
  for (let i = 0; i < 10; i++) {
    const seed = 0xabc000 + 7919 * i;
    const sampling = { temperature: 2, topK: 0, topP: 1 };
    const child = s.forkBranch('r0', { sampling, seed });
    expect(child.sampling).toEqual(r.sampling);
    const oracle = logitsToSamplingProbsFloat64(r.lastTokenScaledLogits, 0, 64, sampling);
    expect(s.step().inputTokens[0]).toBe(sampleCategoricalFloat64(oracle, createDoryPrng(seed).nextFloat64()));
  }
  s.forkBranch('r0', { sampling: { temperature: 1 }, seed: 34 });
  const before = s.getSnapshot();
  for (let retry = 0; retry < 2; retry++) {
    expect(() => s.step()).toThrow(/EOS/);
    expect(s.getSnapshot()).toEqual(before);
  }
});

it('B3: validates every stage, writer and disconnected coda before mutation; permits historical reads', () => {
  const kvCache = createDoryKvCache({ mode: 'last_loop', kLoops: 2, includeShallowCoda: true });
  const input = { tokens: [1], params, startPos: 0, kvCache };
  for (const captureTrace of [true, false]) {
    expect(() => runDoryInputPrelude({ ...input, captureTrace, kLoopsForCoord: 1.5 })).toThrow();
    expect(() => runDoryRecurrentPass({ ...input, captureTrace, kLoops: 2.5, loopIteration: 1,
      prevState: new Float32Array(8), xAnchor: new Float32Array(8), seqLen: 1 })).toThrow();
  }
  const bank = kvCache.allBanks[0];
  for (const tag of [1, -1, 1.5, NaN])
    expect(() => buildTransientKvWorkspace(bank, 0, new Float32Array(16), new Float32Array(16), 1, tag)).toThrow();
  runDoryForwardChunk({ ...input, tokens: [1, 2, 3] });
  const saved = cloneDoryKvCache(kvCache);
  runDoryForwardChunk({ ...input, startPos: 1, writeKv: false });
  expect(() => runDoryForwardChunk({ ...input, startPos: 3, codaKind: 'output_shallow' })).toThrow();
  expect(() => runDoryForwardChunk({ ...input, startPos: 3, params: faultAt(71, 1) })).toThrow();
  compareCache(kvCache, saved);
});

it('B3: late draft, verifier and shallow catch-up throws preserve 104 banks and next draw', () => {
  for (const length of [4, 16]) {
    for (const [stage, visit] of [[0, 2], [71, 3], [71, 4]]) {
      const { kvCache } = prefillDorySelfSpec({
        promptTokens: Array.from({ length }, (_, i) => 6 + i), params, initialSampleUniform: .5,
      });
      const prng = createDoryPrng(11);
      const twin = cloneDoryKvCache(kvCache);
      const twinPrng = prng.clone();
      const args = { pendingToken: 12, gamma: 2, kvCache, prng, params, captureTrace: true,
        explicitVariates: { acceptUniforms: [0, 0] } };
      expect(() => runDorySelfSpecCycle({ ...args, params: faultAt(stage, visit) })).toThrow('test interruption');
      compareCache(kvCache, twin);
      expect(prng.getState()).toBe(twinPrng.getState());
      const a = runDorySelfSpecCycle(args);
      const b = runDorySelfSpecCycle({ ...args, kvCache: twin, prng: twinPrng });
      expect(a.emittedTokens).toEqual(b.emittedTokens);
      expect(prng.getState()).toBe(twinPrng.getState());
      compareCache(kvCache, twin);
    }
  }
});

it('B3: body failures leave cursor forks, replay metadata, checkpoints and IDs identical', () => {
  for (const executionMode of ['standard', 'self_spec'] as const) {
    let interrupt = false;
    const local = { ...params, get lmHead() {
      if (interrupt) throw new Error('head interrupted');
      return params.lmHead;
    }};
    const opts = { initialBranch: { executionMode, kLoops: 4, promptTokens,
      sampling: { temperature: 1 }, seed: 11 } };
    const s = createDorySession({ ...opts, params: local });
    const twin = createDorySession(opts);
    for (const b of [s, twin]) { b.step(); b.seekRecord('r0'); }
    interrupt = true;
    for (const op of [() => s.step(), () => s.step({ branchId: 'b0' }), () => s.reset()]) {
      expect(op).toThrow('head interrupted');
      expect(s.getSnapshot()).toEqual(twin.getSnapshot());
    }
    interrupt = false;
    const actual = s.step(), expected = twin.step();
    expect(actual).toEqual(expected);
    compareCache(s.reconstructKvCacheAtRecord(actual.recordId), twin.reconstructKvCacheAtRecord(expected.recordId));
  }
});
