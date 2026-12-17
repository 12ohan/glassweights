import { describe, expect, it } from 'vitest';
import { describeCellFormula, runGqaSim, stepperCellForState } from '../src/math/gqaSim';
import { describeMambaCellFormula, mambaStepperCellForState, runMambaSim } from '../src/math/mambaSim';
import { moeStepperCellForState, runMoeSim } from '../src/math/moeSim';
import {
  createDefaultHybridModel, createHybridModelParameters, defaultTokenIdsForLength,
  embedTokens, getOrRunHybridExecution, HybridExecutionCache, runHybridExecution,
} from '../src/math/hybridFlow';
import {
  computeDecodeStateDigest, createDecodeSession, createExternalDecodeCacheState, createZeroDecodeCacheState,
  getActiveDecodeStep, navigateDecodeSession, runIncrementalDecodeStep, stepDecodeSession, validateDecodeCacheState,
} from '../src/math/incrementalDecode';

const model = createDefaultHybridModel();
const tokenIds = [0, 1];
const prefill = { newTokenIds: tokenIds, prevState: null };

describe('Hybrid simulator input contracts', () => {
  for (const run of [runMambaSim, runGqaSim, runMoeSim]) {
    it(`${run.name} rejects invalid T and X before reuse and preserves finite clamping`, () => {
      const good = run(2);
      for (const bad of [NaN, -Infinity, Infinity]) {
        expect(() => run(bad)).toThrow(RangeError);
        expect(() => run(2, { X: new Float32Array(16).fill(bad) })).toThrow(RangeError);
      }
      for (const size of [1, 15, 17]) {
        expect(() => run(2, { X: new Float32Array(size) })).toThrow(RangeError);
      }
      expect(run(2)).toBe(good);
      expect(run(43).tokens).toBe(16);
      expect(run(-1).tokens).toBe(1);
    });
  }

  it('computes input RMS from channel-major raw X with explicit epsilon, not X_mod', () => {
    const X = Float32Array.from({ length: 16 }, (_, i) => i + 1);
    const eps = 0.5;
    const preNormMod = { shift: new Float32Array(8).fill(3), scale: new Float32Array(8).fill(-0.5) };
    const m = runMambaSim(2, { X, preNormMod, eps });
    const g = runGqaSim(2, { X, preNormMod, rmsEps: eps });
    for (const t of [0, 1]) {
      const rms = (x: Float32Array) => Math.fround(Math.sqrt(eps +
        x.filter((_, i) => i % 2 === t).reduce((a, v) => a + v * v, 0) / 8));
      const raw = rms(X);
      const mod = rms(m.X_mod!);
      expect(raw).not.toBe(mod);
      const cell = { tensor: 'input', row: t, col: 0 } as const;
      expect(describeMambaCellFormula(m, cell).subEquation).toContain(raw.toFixed(3));
      expect(describeCellFormula(g, cell).subEquation).toContain(raw.toFixed(3));
      expect(m.rms_in[t]).toBe(mod);
      expect(g.rms[t]).toBe(mod);
      const norm = { ...cell, tensor: 'rmsnorm' } as const;
      expect(describeMambaCellFormula(m, norm).subEquation).toContain('X_mod');
      expect(describeCellFormula(g, norm).subEquation).toContain('X_mod');
    }
  });

  it('never returns a nonfinite or fractional stepper coordinate', () => {
    expect(() => mambaStepperCellForState(runMambaSim(2), NaN, 4, 0)).toThrow();
    expect(() => stepperCellForState(runGqaSim(2), 0, 1, NaN)).toThrow();
    expect(() => moeStepperCellForState(runMoeSim(2), 5, 0, Infinity, 1)).toThrow();
    expect(moeStepperCellForState(runMoeSim(2), 3, 0, 0.8, 3.1)).toMatchObject({ tokenIndex: 1, expertId: 3 });
  });
});

describe('Cache and ownership boundaries', () => {
  it('normalizes labels and IDs once, rejects invalid indices before embedding or lookup', () => {
    const cache = new HybridExecutionCache();
    const run = (ids: number[], labels?: string[]) => getOrRunHybridExecution(model, cache,
      { tokenIds: ids, tokenLabels: labels });
    const valid = run([0, 31]);
    expect(run([-2, 40.4])).toBe(valid);
    expect(() => run([NaN, 31])).toThrow();
    expect(() => runIncrementalDecodeStep(model, { ...prefill, newTokenIds: [Infinity] })).toThrow();
    expect(() => defaultTokenIdsForLength(NaN)).toThrow();
    for (const id of [NaN, -1, 0.5, 32]) expect(() => embedTokens([id], model.W_embed, 8)).toThrow();
    expect(cache.size).toBe(1);
    expect(run(tokenIds, ['a\u001fb', 'c']).executionId).not.toBe(run(tokenIds, ['a', 'b\u001fc']).executionId);
    const session = createDecodeSession(model);
    const blank = getActiveDecodeStep(stepDecodeSession(session, 3, ''));
    const absent = getActiveDecodeStep(stepDecodeSession(session, 3));
    expect(blank.newTokenLabels).toEqual(['']);
    expect(absent.newTokenLabels).toEqual([model.vocab[3]]);
    expect(blank.executionId).not.toBe(absent.executionId);
  });

  it('retains exactly the pins at equality, otherwise evicts only non-pin LRU', () => {
    for (const cap of [1, 3]) {
      const policy = { retainedTraceBays: [1], maxRetainedTraces: cap };
      for (const exec of [runHybridExecution(model, { tokenIds, ...policy }), runIncrementalDecodeStep(model, { ...prefill, ...policy })]) {
        const bytes = exec.retainedTypedArrayBytes();
        const pin = exec.getLayerTrace(1);
        const second = exec.getLayerTrace(2);
        exec.getLayerTrace(3);
        const again = exec.getLayerTrace(2);
        expect(again.sim.Y).toEqual(second.sim.Y);
        expect(again === second).toBe(cap > 1);
        exec.getLayerTrace(6);
        expect(exec.retainedTraceBayIds()).toEqual(cap === 1 ? [1] : [1, 2, 6]);
        expect(exec.getLayerTrace(1)).toBe(pin);
        if (cap === 1) expect(exec.retainedTypedArrayBytes()).toBe(bytes);
      }
    }
  });

  it('rejects impossible cache options even on hits', () => {
    const cache = new HybridExecutionCache();
    getOrRunHybridExecution(model, cache, { tokenIds });
    for (const cap of [NaN, Infinity, -1, 0, 0.5]) {
      expect(() => new HybridExecutionCache(cap)).toThrow();
      expect(() => createHybridModelParameters({ maxRetainedWeightBays: cap })).toThrow();
      expect(() => getOrRunHybridExecution(model, cache, { tokenIds, maxRetainedTraces: cap })).toThrow();
      expect(() => runIncrementalDecodeStep(model, { ...prefill, maxRetainedTraces: cap })).toThrow();
      expect(() => createZeroDecodeCacheState(model, { maxTokens: cap })).toThrow();
    }
    const pins = { retainedTraceBays: [1, 2], maxRetainedTraces: 1 };
    expect(() => runHybridExecution(model, { tokenIds, ...pins })).toThrow();
    expect(getOrRunHybridExecution(model, cache, { tokenIds, maxRetainedTraces: 1 }).retainedTraceBayIds()).toHaveLength(1);
  });

  it('isolates private replay inputs and exposed sequence IDs from all mutable views', () => {
    const exec = runHybridExecution(model, { tokenIds, retainedTraceBays: [1] });
    const expected = runHybridExecution(model, { tokenIds }).getMoeTrace(2);
    expect(exec.X_embed.buffer).not.toBe(exec.residualStreams[0].buffer);
    exec.tokenIds.fill(30);
    exec.X_embed.fill(4);
    exec.residualStreams[1].fill(3);
    exec.getMambaTrace(1).Y.fill(2);
    expect(exec.getMoeTrace(2).Y).toEqual(expected.Y);
    expect(exec.getMoeTrace(2).tokenIds).toEqual(expected.tokenIds);
    const step = runIncrementalDecodeStep(model, prefill);
    step.sequenceTokenIds.fill(30);
    expect(Array.from(step.nextState.prefixTokenIds)).toEqual(tokenIds);
    validateDecodeCacheState(model, step.nextState);
  });
});

describe('Incremental snapshot integrity', () => {
  it('rejects either nonzero P=0 state before construction, even with a recomputed digest', () => {
    for (const key of ['convState', 'ssmState'] as const) {
      const zero = createZeroDecodeCacheState(model);
      zero.mambaStates.get(1)![key][0] = 0.5;
      const changed = { ...zero, stateDigest: computeDecodeStateDigest(zero) };
      expect(() => createExternalDecodeCacheState(model, zero)).toThrow(/P=0/);
      expect(() => validateDecodeCacheState(model, changed)).toThrow(/P=0/);
      expect(() => runIncrementalDecodeStep(model, { ...prefill, prevState: changed })).toThrow(/P=0/);
    }
    const valid = createExternalDecodeCacheState(model, createZeroDecodeCacheState(model));
    expect(runIncrementalDecodeStep(model, { ...prefill, prevState: valid }).logits)
      .toEqual(runHybridExecution(model, { tokenIds }).lmHead.logits);
  });

  it('validates model identity, typed tensors, precision and labels before coercion', () => {
    const state = runIncrementalDecodeStep(model, prefill).nextState;
    expect(() => validateDecodeCacheState(model, { ...state, modelId: 'other' })).toThrow(/modelId/);
    expect(() => validateDecodeCacheState(model, { ...state, precisionMetadata: 'bf16' })).toThrow();
    const badM = new Map(state.mambaStates);
    const m = badM.get(1)!;
    badM.set(1, { ...m, convState: new Float64Array(m.convState) as unknown as Float32Array });
    expect(() => validateDecodeCacheState(model, { ...state, mambaStates: badM })).toThrow();
    expect(() => createExternalDecodeCacheState(model, { ...state, mambaStates: badM })).toThrow();
    badM.set(1, { ...m, storageDtypeMetadata: { ...m.storageDtypeMetadata, ssm: 'bf16' as 'fp32' } });
    expect(() => validateDecodeCacheState(model, { ...state, mambaStates: badM })).toThrow();
    expect(() => createExternalDecodeCacheState(model, { ...state, mambaStates: badM })).toThrow(/dtype/);
    expect(() => createExternalDecodeCacheState(model, { ...state, precisionMetadata: 'bf16' })).toThrow(/dtype/);
    expect(() => createExternalDecodeCacheState(model, { ...state, modelId: 'other' })).toThrow(/model/);
    expect(() => createExternalDecodeCacheState(model, { ...state, parameterFingerprint: 'other' })).toThrow(/model/);
    for (const ids of [[1, 1.5], [NaN, 2], [-2, 0], [32, 1], [3]]) {
      expect(() => createExternalDecodeCacheState(model, { ...state, prefixTokenIds: ids })).toThrow();
    }
    expect(() => createExternalDecodeCacheState(model, { ...state, prefixTokenLabels: ['a'] })).toThrow();
    const external = createExternalDecodeCacheState(model,
      { ...state, prefixTokenIds: undefined, prefixTokenLabels: undefined });
    expect(Array.from(external.prefixTokenIds)).toEqual([-1, -1]);
    validateDecodeCacheState(model, state);
  });

  it('refreshes a private replay snapshot only for a validated changed digest', () => {
    const wrapper = { ...runIncrementalDecodeStep(model, prefill).nextState };
    const step = () => runIncrementalDecodeStep(model,
      { newTokenIds: [2], prevState: wrapper, retainedTraceBays: [] });
    const first = step();
    const state = wrapper.mambaStates.get(1)!.ssmState;
    const prior = state[0];
    state[0] += 1;
    expect(step).toThrow(/stateDigest/);
    wrapper.stateDigest = computeDecodeStateDigest(wrapper);
    const second = step();
    expect(first.getMambaTrace(1).H_prev[0]).toBe(prior);
    expect(second.getMambaTrace(1).H_prev[0]).toBe(state[0]);
  });

  it('inherits seeded 6/BF16, honors total capacity and preserves old-step branching', () => {
    const initialState = runIncrementalDecodeStep(model,
      { ...prefill, maxTokens: 6, precisionMetadata: 'bf16' }).nextState;
    const opts = { initialState, promptTokenIds: tokenIds };
    expect(() => createDecodeSession(model, { ...opts, maxTokens: 7 })).toThrow();
    expect(() => createDecodeSession(model, { ...opts, precisionMetadata: 'fp8_selective' })).toThrow();
    expect(() => createDecodeSession(model, { ...opts, promptTokenIds: [0, 1, 2, 3, 4] })).toThrow();
    const root = createDecodeSession(model, opts);
    expect(root).toMatchObject({ maxTokens: 6, precisionMetadata: 'bf16' });
    expect(() => navigateDecodeSession(root, NaN)).toThrow();
    expect(() => getActiveDecodeStep({ ...root, activeStepIndex: 0.2 })).toThrow();
    const final = stepDecodeSession(stepDecodeSession(root, 2), 3);
    expect(stepDecodeSession(final, 4)).toBe(final);
    const fork = stepDecodeSession(navigateDecodeSession(final, -1), 4);
    expect(fork.branches.size).toBe(2);
    expect(getActiveDecodeStep(fork).sequenceTokenIds.at(-1)).toBe(4);
    expect(getActiveDecodeStep(final).sequenceTokenIds.at(-1)).toBe(3);
    validateDecodeCacheState(model, initialState);
  });
});

describe('Decode cache Mamba buffer type-check ordering', () => {
  it('reports Float32 type error before buffer aliasing when plain arrays are passed', () => {
    const prefillState = runIncrementalDecodeStep(model, { newTokenIds: [0, 1], prevState: null }).nextState;
    const ext = createExternalDecodeCacheState(model, prefillState);
    const badMap = new Map(ext.mambaStates);
    const m1 = badMap.get(1)!;
    badMap.set(1, {
      ...m1,
      convState: Array.from(m1.convState) as unknown as Float32Array,
      ssmState: Array.from(m1.ssmState) as unknown as Float32Array,
    });
    expect(() => validateDecodeCacheState(model, { ...ext, mambaStates: badMap })).toThrow(/Float32/i);
  });
});
