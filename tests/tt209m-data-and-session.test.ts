import { describe, expect, expectTypeOf, it, vi } from 'vitest';
import {
  getLoadedTt209mTraces,
  getTt209mSpec,
  loadTt209mTraces,
  resetTracesCacheForTest,
  unpackFlatTensor2D,
  unpackFlatTensor3D,
  unpackSymMatrix,
} from '../src/tt209m/dataLoader';
import {
  createTt209mSession,
  MAX_TT209M_BRANCHES,
  TT209M_SESSION_RAM_CAP_BYTES,
} from '../src/tt209m/session';
import {
  ALL_ARM_IDS,
  escapeHtml,
  findForbiddenTt209mString,
  formatRollbackDrift,
  sanitizeUiText,
} from '../src/tt209m/types';

function scanAllStrings(obj: unknown, path = '$'): string[] {
  const hits: string[] = [];
  if (typeof obj === 'string') {
    const hit = findForbiddenTt209mString(obj);
    if (hit) hits.push(`${path}: ${hit}`);
    return hits;
  }
  if (Array.isArray(obj)) {
    for (let i = 0; i < obj.length; i++) {
      hits.push(...scanAllStrings(obj[i], `${path}[${i}]`));
    }
    return hits;
  }
  if (obj && typeof obj === 'object') {
    for (const [k, v] of Object.entries(obj)) {
      hits.push(...scanAllStrings(v, `${path}.${k}`));
    }
  }
  return hits;
}

describe('TT209M Data Bundle, Lazy Trace Loader, Hygiene & CoW Session', () => {
  it('loads spec_and_telemetry.json with 0 B diff across all 9 checkpoints & < 0.05% zero-weight proof', () => {
    const spec = getTt209mSpec();
    expect(spec.schemaVersion).toBe('tt209m-glassweights-spec-v1');
    expect(spec.executedInBrowser).toBe(false);

    // 0 B diff across 3 Royer Tower A + 6 Tower B checkpoints
    expect(spec.checkpoints.allZeroByteDiff).toBe(true);
    expect(spec.checkpoints.totalIntegrityErrors).toBe(0);
    expect(spec.checkpoints.towerABackbones).toHaveLength(3);
    expect(spec.checkpoints.towerBArms).toHaveLength(6);

    for (const ckpt of [...spec.checkpoints.towerABackbones, ...spec.checkpoints.towerBArms]) {
      expect(ckpt.diffBytes).toBe(0);
      expect(ckpt.integrityErrorCount).toBe(0);
      expect(ckpt.headerTotalBytes + ckpt.payloadBytes).toBe(ckpt.totalFileBytes);
    }
    for (const ta of spec.checkpoints.towerABackbones) {
      expect(ta.safetensorsSha256).toHaveLength(64);
      expect(ta.upstreamSourcePtSha256).toHaveLength(64);
    }

    // Zero-weight-redistribution proof
    expect(spec.zeroWeightRedistributionProof.rawCheckpointWeightsIncluded).toBe(false);
    expect(spec.zeroWeightRedistributionProof.backboneMatricesIncluded).toBe(false);
    expect(spec.zeroWeightRedistributionProof.singularVectorsExcluded).toBe(true);
    expect(spec.zeroWeightRedistributionProof.exportedParamRatioPct).toBeLessThan(0.05);
    expect(spec.zeroWeightRedistributionProof.maxNumericArrayLength).toBeLessThanOrEqual(4096);

    // Findings ledger & EXPLORATORY WSD reconciliation
    expect(spec.findingsLedger.count).toBe(20);
    expect(spec.findingsLedger.entries).toHaveLength(20);
    expect(spec.stageDScoreboard.scalingScoutSummary).toHaveLength(5);
    const wsd3000 = spec.stageDScoreboard.scalingScoutSummary[4]!;
    expect(wsd3000.epistemicTag).toBe('EXPLORATORY');
    expect(wsd3000.continuationSteps).toBe(38147);
    expect(wsd3000.steps).toBe(45776);

    // Case B 2.9x ln_2 drift vs Arm 1 baseline
    const caseBDiv = spec.learnedParameters.byArm.case_b.crossTowerDivergence;
    const arm1Div = spec.learnedParameters.byArm.arm1_rope.crossTowerDivergence;
    const ln2Init = caseBDiv.vsTowerBInit!.submoduleMeans.ln_2!.relL2;
    const ln2Base = arm1Div.vsTowerA.submoduleMeans.ln_2!.relL2;
    expect(ln2Init / ln2Base).toBeGreaterThan(2.8);

    expect(scanAllStrings(spec)).toEqual([]);
  });

  it('lazy-loads traces.json with deduplication, Gate 0 = 0.0 parity, and zero forbidden strings', async () => {
    resetTracesCacheForTest();
    expect(getLoadedTt209mTraces()).toBeNull();

    const [t1, t2] = await Promise.all([loadTt209mTraces(), loadTt209mTraces()]);
    expect(t1).toBe(t2);
    expect(getLoadedTt209mTraces()).toBe(t1);
    expect(t1.schemaVersion).toBe('tt209m-glassweights-traces-v1');
    expect(t1.gate0ParityProof.allArmsPassed).toBe(true);
    expect(t1.gate0ParityProof.verifiedMaxAbsLogitDiff).toBe(0.0);
    expect(t1.gate0ParityProof.verifiedMaxAbsKvDiff).toBe(0.0);
    expect(t1.gate0ParityProof.cacheImmutabilitySha1Verified).toBe(true);

    // Verify 26x chunk-start sink suppression (Arm 1 11.54% vs Arm 3 0.44%)
    const arm1Cs = unpackFlatTensor2D(
      t1.niahTrace.conditions.spliced_4x240.byArm.arm1_rope.chunkStartMass,
    ).data;
    const arm3Cs = unpackFlatTensor2D(
      t1.niahTrace.conditions.spliced_4x240.byArm.arm3_dilution.chunkStartMass,
    ).data;
    const mean = (arr: Float32Array) => arr.reduce((a, b) => a + b, 0) / arr.length;
    expect(mean(arm1Cs)).toBeGreaterThan(0.11);
    expect(mean(arm3Cs)).toBeLessThan(0.005);

    // Verify Case B E1b 4x256 newly measured sinks
    const caseBE1b = t1.niahTrace.e1b4x256Companion.byArm.case_b;
    expect(unpackFlatTensor2D(caseBE1b.towerBSinkPos0_contiguous).data).toHaveLength(288);
    expect(unpackFlatTensor2D(caseBE1b.towerBChunkStartSum_spliced_4x256).data).toHaveLength(288);

    // Unpack 3D and SymMatrix helpers
    const wDil = unpackFlatTensor3D(getTt209mSpec().learnedParameters.byArm.case_b.bridges!.wDil);
    expect(wDil.d0).toBe(24);
    expect(wDil.d1).toBe(12);
    expect(wDil.d2).toBe(12);
    expect(wDil.data).toHaveLength(24 * 12 * 12);

    const cosSym = unpackSymMatrix(getTt209mSpec().learnedParameters.byArm.arm3_dilution.dctSlot!.eSlotCosineMatrix);
    expect(cosSym.order).toBe(17);
    expect(cosSym.data).toHaveLength(17 * 17);
    expect(cosSym.data[0]).toBe(1.0);

    expect(scanAllStrings(t1)).toEqual([]);
  });

  it('preserves >= 6 sig figs in formatRollbackDrift and enforces UI string hygiene', () => {
    expect(formatRollbackDrift(0)).toBe('0.0');
    expect(formatRollbackDrift(3.814697265625e-6)).toBe('3.814697e-6');
    expect(formatRollbackDrift(7.62939453125e-6)).toBe('7.629395e-6');
    expect(formatRollbackDrift(15.9721)).toBe('15.972');

    expect(findForbiddenTt209mString('Infinity')).toBe('Infinity');
    expect(findForbiddenTt209mString('value = \u221e')).toBe('infinity-symbol');
    expect(findForbiddenTt209mString('loss NaN')).toBe('NaN');
    expect(findForbiddenTt209mString('label undefined')).toBe('undefined');
    expect(findForbiddenTt209mString('Arm 3 Dilution D4')).toBeNull();
    expect(findForbiddenTt209mString(sanitizeUiText('Infinity \u221e NaN undefined'))).toBeNull();
  });

  it('enforces bounded <= 3 CoW branches, <= 12 MiB RAM, and assertTt209mInvariants', async () => {
    const traces = await loadTt209mTraces();
    const session = createTt209mSession();

    expect(session.getVisibleArmIds()).toEqual(ALL_ARM_IDS);
    session.patchState({ showBonusArms: false, activeArmId: 'arm3_b32_mbe' });
    expect(session.getState().activeArmId).toBe('arm3_dilution');
    session.patchState({ showBonusArms: true });

    for (let i = 0; i < 6; i++) {
      session.forkMiniBranch();
    }
    expect(session.getBranches().length).toBeLessThanOrEqual(MAX_TT209M_BRANCHES);
    expect(session.measureMemoryBytes()).toBeLessThanOrEqual(TT209M_SESSION_RAM_CAP_BYTES);

    const audit = session.assertTt209mInvariants(traces);
    expect(audit.ok).toBe(true);
    expect(audit.errors).toEqual([]);
    expect(audit.gate0MaxLogitDiff).toBe(0.0);
    expect(audit.memoryWithin12MiB).toBe(true);
  });

  it('recomputes branch weightsSha256 & logits cleanly on cross-arm MBE/sampler calls [H8] and escapes HTML [M6]', () => {
    const session = createTt209mSession({ activeArmId: 'arm3_dilution' });
    const initialBranch = session.getActiveBranch();
    expect(initialBranch.armId).toBe('arm3_dilution');

    // Switch top-bar arm to arm1_rope and invoke runMiniMbeCheck: digest & logits must update to arm1_rope
    session.patchState({ activeArmId: 'arm1_rope' });
    session.runMiniMbeCheck();
    const afterMbe = session.getActiveBranch();
    expect(afterMbe.armId).toBe('arm1_rope');
    expect(afterMbe.weightsSha256).not.toBe(initialBranch.weightsSha256);
    expect(afterMbe.mbeRollback.armId).toBe('arm1_rope');
    expect(afterMbe.samplerRun.armId).toBe('arm1_rope');

    // Switch to case_b and invoke runMiniSampler: digest & rollback must update to case_b
    session.patchState({ activeArmId: 'case_b' });
    session.runMiniSampler('edlm_k8');
    const afterSmp = session.getActiveBranch();
    expect(afterSmp.armId).toBe('case_b');
    expect(afterSmp.weightsSha256).not.toBe(afterMbe.weightsSha256);
    expect(afterSmp.mbeRollback.armId).toBe('case_b');
    expect(afterSmp.samplerRun.armId).toBe('case_b');

    // HTML escaping guard
    expect(escapeHtml('<script>"a&b\'</script>')).toBe(
      '&lt;script&gt;&quot;a&amp;b&#39;&lt;/script&gt;',
    );
  });
});

it('fails closed on invalid rows, coverage, aggregates and checkpoint links', async () => {
  const session = createTt209mSession();
  const traces = await loadTt209mTraces();
  const proof = traces.gate0ParityProof;
  const row = proof.byArm.arm1_rope;
  for (const invalid of [
    { ...proof, allArmsPassed: false },
    { ...proof, armsVerified: proof.armsVerified.slice(1) },
    { ...proof, armsVerified: [...proof.armsVerified.slice(1), proof.armsVerified[1]] },
    ...[{ passed: false }, { firewall_sha1_invariant: false }, { max_row_sum_err: NaN },
      { max_logit_diff: 1 }, { arm_id: 'case_b' as const }].map(change => ({
      ...proof, byArm: { ...proof.byArm, arm1_rope: { ...row, ...change } },
    })),
  ]) {
    expect(session.assertTt209mInvariants({ ...traces, gate0ParityProof: invalid }))
      .toMatchObject({ ok: false, tracesVerified: false });
  }
  expect(session.assertTt209mInvariants({ ...traces, checkpointSha256ByArm: {
    ...traces.checkpointSha256ByArm, case_b: '0'.repeat(64),
  }})).toMatchObject({ ok: false, tracesVerified: false });
  expect(session.assertTt209mInvariants(null).tracesVerified).toBe(false);
});

it('checks every packed shape, numeric entry, descriptor, inverse, candidate and prediction contract', async () => {
  function count(node: unknown): number {
    if (typeof node === 'number') {
      if (!Number.isFinite(node)) throw Error('nonfinite entry');
      return 1;
    }
    if (!node || typeof node !== 'object') return 0;
    if ('shape' in node && 'values' in node) {
      const dims = node.shape as number[];
      expect(dims.every(n => Number.isInteger(n) && n > 0)).toBe(true);
      expect(node.values).toHaveLength(dims.reduce((a, b) => a * b));
    }
    return Object.values(node).reduce<number>((n, child) => n + count(child), 0);
  }
  const spec = getTt209mSpec();
  const t = await loadTt209mTraces();
  expect([count(spec.learnedParameters), count(spec), count(t)]).toEqual([14815, 18055, 57423]);
  expect(t.niahTrace.candidateTokenIds.map(row => row.length)).toEqual([2, 2, 2, 2]);
  expect(Object.values(spec.stageDScoreboard.arms).filter(r => r.phase3.d4_learned_stats === null)).toHaveLength(4);
  for (const cp of spec.checkpoints.towerBArms) for (const d of cp.nonBackboneKeys) {
    const n = d.shape.reduce((a, b) => a * b, 1);
    expect('key' in d ? d.params : d.totalParams / d.count).toBe(n);
  }
  for (const id of ALL_ARM_IDS) {
    const p = spec.learnedParameters.byArm[id];
    if (p.d4) expect(p.d4.preTransformInverses).toEqual({ uBeta: 'log(expm1(beta))', uTau: 'log(tau)' });
    if (p.bridges) for (const [k, op] of Object.entries(p.bridges.svdSpectra.ops)) {
      expect(('top8' in op ? op.top8 : op.top16).shape).toEqual([24, k.startsWith('m') ? 16 : 8]);
    }
    for (const div of Object.values(p.crossTowerDivergence)) {
      for (const key of ['wte', 'ln_f'] as const) expect(div.embedSummary[key].cos).toBeTypeOf('number');
    }
    for (const c of Object.values(t.niahTrace.conditions))
      for (const pred of c.byArm[id].top5Predictions) expect(pred.logit).toBeTypeOf('number');
    for (const pred of t.diffusionRepairTrace.e3b.byArm[id].pass2Top5)
      expect(Object.keys(pred).sort()).toEqual(['prob', 'text', 'tokenId']);
    for (const item of t.diffusionRepairTrace.e3a.items) {
      expect(item.candidateTokenIds.every(Number.isInteger)).toBe(true);
      expect(item.byArm[id].inBlockSuffixAttn).toHaveLength(spec.architectureSpec.arms[id].logitMode === 'option2c' ? 17 : 16);
    }
  }
});

it('preserves historical revisions and recomputes each canonical Git LFS pointer (metadata, not raw weights)', async () => {
  const { createHash } = await import('node:crypto');
  const { default: manifest } = await import('./tt209m-retrieval-v1.json');
  const cps = getTt209mSpec().checkpoints;
  expect(manifest).toHaveLength(9);
  for (const [i, cp] of [...cps.towerABackbones, ...cps.towerBArms].entries()) {
    const data = `version https://git-lfs.github.com/spec/v1\noid sha256:${cp.safetensorsSha256}\nsize ${cp.totalFileBytes}\n`;
    expect(manifest[i]).toEqual({
      repo: cp.repoId, path: cp.filename, historical: cp.pinnedCommitSha,
      retrieval: cp.armId ? '9ca54c98993f0a293169e0937e841d6bcac36f51' : cp.pinnedCommitSha,
      bytes: cp.totalFileBytes, sha256: cp.safetensorsSha256,
      pointer: createHash('sha1').update(`blob ${data.length}\0${data}`).digest('hex'),
    });
  }
});

it('uses the saved weight seed for every decoder and separates the draw tape', async () => {
  const { runMiniSamplerBlock } = await import('../src/tt209m/miniEngine');
  const s = createTt209mSession();
  const main = s.getActiveBranch();
  const fork = s.forkMiniBranch();
  // Fixed TS controls from explicitly constructing weights at each seed before sampling.
  expect(main.weightsSha256).toBe('3a5b6a4d3e3c5b8e8c414d90a43e319b27773c84895db2b7dfb7d6a78c236be7');
  expect(fork.weightsSha256).toBe('696055e93ed6984cd3f642a69fc033f7acc338767e10652c6a8fda58dec59eda');
  expect([main, fork].map(b => b.lastLogitsSnapshot[0])).toEqual([-0.3432272672653198, 0.6169790625572205]);
  expect(main.samplerRun.ess).toBeCloseTo(4.549793618614259, 12);
  expect(fork.samplerRun.ess).toBeCloseTo(6.278575248673818, 12);
  expect(fork.samplerRun.tokens).toEqual([50, 2, 28, 7]);
  expect(runMiniSamplerBlock(fork.armId, 'static_t16', 7777, fork.seed).tokens).toEqual([6, 2, 56, 50]);
  expect(runMiniSamplerBlock(fork.armId, 's2d2_reject_only', 7777, fork.seed))
    .toMatchObject({ tokens: [53, 48, 3, 57], rejected: 1, nfe: 4 });
  for (const arm of ['arm3_dilution', 'case_b', 'arm1_rope', 'arm2_nope'] as const) {
    for (const kind of ['edlm_k8', 'static_t16', 's2d2_reject_only'] as const) {
      const run = s.runMiniSampler(kind, arm);
      expect(run).toEqual(runMiniSamplerBlock(arm, kind, 7777 + s.getActiveBranch().stepCount, fork.seed));
    }
  }
});

it('stages eviction and sequence changes after eval succeeds; callers cannot mutate the store', async () => {
  const engine = await import('../src/tt209m/miniEngine');
  const s = createTt209mSession();
  s.forkMiniBranch();
  const b = s.forkMiniBranch();
  b.lastLogitsSnapshot.fill(0);
  expect(s.getActiveBranch().lastLogitsSnapshot[0]).not.toBe(0);
  const before = structuredClone(s.getBranches());
  const fault = vi.spyOn(engine, 'createMiniModelForArm').mockImplementationOnce(() => { throw Error('injected'); });
  try { expect(() => s.forkMiniBranch()).toThrow('injected'); } finally { fault.mockRestore(); }
  expect(s.getBranches()).toEqual(before);
  expect(s.forkMiniBranch().id).toBe('b3');
  expect(() => s.switchMiniBranch('b0')).toThrow();
});

it('normalizes initial and patched state before building branches', () => {
  const s = createTt209mSession({ selectedLayer: NaN, activeArmId: 'case_b', samplerKind: undefined, e3aStep: 200 });
  expect(s.getActiveBranch().label).toContain('case_b');
  expect(s.getState()).toMatchObject({ selectedLayer: 15, samplerKind: 'edlm_k8', e3aStep: 15 });
  s.patchState({ activeArmId: undefined, e3aItemIdx: NaN as 0, selectedLayer: 0.6, samplerBlockIdx: Infinity });
  expect(s.getState()).toMatchObject({ activeArmId: 'case_b', selectedLayer: 1, e3aItemIdx: 0, samplerBlockIdx: 0 });
  expect(() => s.patchState({ activeBranchId: 'invalid' })).toThrow();
  expect(() => s.patchState({ viewId: 'other' as 'macro' })).toThrow();
});

it('rejects malformed packing, slots, token/cache boundaries, temperatures, draws and nonfinite values', async () => {
  const { assembleMbeSlotTable, exactEntropyFp32, sampleCategoricalFp64, computeEdlmImportanceWeights } =
    await import('../src/tt209m/operators');
  const { createMiniModelForArm, towerAPrefillPrompt, towerAReadonlyStep, denoiseSingleBlock,
    rollbackCacheBeforePrev } = await import('../src/tt209m/miniEngine');
  const f = new Float32Array([1, 2]);
  const model = createMiniModelForArm('arm3_dilution');
  const { cache } = towerAPrefillPrompt(model, [1, 2]);
  const sym = { order: 2, values: [1, 2], diagonal: 1, layout: '', dtype: '' };
  for (const fn of [
    () => unpackSymMatrix(sym), () => unpackSymMatrix({ ...sym, order: -3 }),
    () => unpackFlatTensor2D({ ...sym, shape: [1, 1] }),
    () => unpackFlatTensor2D({ ...sym, shape: [0.5, 4] }),
    () => unpackFlatTensor3D({ ...sym, shape: [1, 1, 2], values: [0, NaN] }),
    () => assembleMbeSlotTable(new Float32Array(4), 4, 4, 1, true, false),
    () => towerAPrefillPrompt(model, [-1]), () => towerAPrefillPrompt(model, []),
    () => towerAReadonlyStep(model, [64], cache), () => towerAReadonlyStep(model, [2], cache.slice(1)),
    () => denoiseSingleBlock(model, [60, 60, 60, 60], cache, { blockOffset: 2 }),
    () => rollbackCacheBeforePrev(cache, [null, null], 3),
    () => exactEntropyFp32(f, 1, 2, NaN, 2), () => exactEntropyFp32(f, 1, 2, 1, 3),
    () => sampleCategoricalFp64(f, 1, 2, [], 0.1, 2),
    () => sampleCategoricalFp64(f, 1, 2, [1], 0.1, 2),
    () => sampleCategoricalFp64(f, 1, 2, [0], -1, 2),
    () => sampleCategoricalFp64(new Float32Array([1, NaN]), 1, 2, [0], 1, 2),
    () => computeEdlmImportanceWeights([1], [NaN]),
  ]) expect(fn).toThrow();
  expect(sampleCategoricalFp64(f, 1, 2, [], 0, 2).tokens[0]).toBe(1);
});

it('rejects malformed measured rows before presentation, independently of the gate headline', async () => {
  const { readTraces } = await import('../src/tt209m/data/tracesLoader');
  const t = await loadTt209mTraces();
  for (const row of [
    t.diffusionRepairTrace.e3b.byArm.case_b.pass1SlotConf,
    t.mbeBoundaryTrace.byArm.case_b.k2SlotConfidence,
    t.niahTrace.conditions.spliced_4x240.byArm.case_b.sinkMassPos0.values,
  ]) {
    const clone = structuredClone({ t, row });
    (clone.row as number[])[3] = NaN;
    expect(() => readTraces(clone.t, getTt209mSpec())).toThrow(/case_b/);
  }
  const clone = structuredClone(t);
  Reflect.set(clone.samplerTrace.byArm.case_b.samplers.edlm_k8.blockSummaries[8], 'ess', NaN);
  expect(() => readTraces(clone, getTt209mSpec())).toThrow(/case_b/);
});

it('preserves the absent E1b attention measurements in Case B', () => {
  const { arms } = getTt209mSpec().stageDScoreboard;
  for (const key of ['e1b_contiguous', 'e1b_spliced_4x256'] as const) {
    const row = arms.case_b.phase3[key];
    expectTypeOf(row.e2b_tower_b_f_attn_tok0).toEqualTypeOf<number | null | undefined>();
    expect(row).not.toHaveProperty('e2b_tower_b_f_attn_tok0');
    expect(arms.arm1_rope.phase3[key].e2b_tower_b_f_attn_tok0).toBeTypeOf('number');
  }
});


it('defers all mini simulator inference until first explicit request while preserving determinism (#69)', async () => {
  const engine = await import('../src/tt209m/miniEngine');
  const spyModel = vi.spyOn(engine, 'createMiniModelForArm');
  const spyDenoise = vi.spyOn(engine, 'denoiseSingleBlock');
  const spyMbe = vi.spyOn(engine, 'rollbackForMiniModel');
  const spySample = vi.spyOn(engine, 'sampleMiniWithDraws');
  const spyRunMbe = vi.spyOn(engine, 'runMiniMbeRollbackCheck');
  const spyRunSmp = vi.spyOn(engine, 'runMiniSamplerBlock');
  try {
    const s = createTt209mSession();
    expect(spyModel).not.toHaveBeenCalled();
    expect(spyDenoise).not.toHaveBeenCalled();
    expect(spyMbe).not.toHaveBeenCalled();
    expect(spySample).not.toHaveBeenCalled();
    expect(spyRunMbe).not.toHaveBeenCalled();
    expect(spyRunSmp).not.toHaveBeenCalled();
    expect(s.peekActiveBranch()).toBeNull();
    expect(s.measureMemoryBytes()).toBe(0);
    const emptySnap = s.snapshot();
    expect(emptySnap.branches).toHaveLength(0);
    s.restore(emptySnap);
    expect(() => s.patchState({ activeBranchId: 'invalid' })).toThrow();
    expect(spyModel).not.toHaveBeenCalled();

    // Requesting only static_t16 sampler must not run MBE rollback or EDLM
    const smp = s.runMiniSampler('static_t16');
    expect(smp.samplerKind).toBe('static_t16');
    expect(smp.nfe).toBe(4);
    expect(spyModel).toHaveBeenCalledTimes(1);
    expect(spyMbe).not.toHaveBeenCalled();
    expect(spyRunMbe).not.toHaveBeenCalled();

    // Fresh session: requesting only MBE rollback must not run sampler
    spyModel.mockClear(); spyMbe.mockClear(); spySample.mockClear(); spyRunSmp.mockClear();
    const sMbe = createTt209mSession();
    const rb = sMbe.runMiniMbeCheck();
    expect(rb.armId).toBe('arm3_dilution');
    expect(rb.firewallSha1Invariant).toBe(true);
    expect(spyModel).toHaveBeenCalledTimes(1);
    expect(spySample).not.toHaveBeenCalled();
    expect(spyRunSmp).not.toHaveBeenCalled();

    // Fresh session: entering Mini Sim via getActiveBranch constructs model once and stays deterministic
    spyModel.mockClear();
    const sDet = createTt209mSession();
    const main = sDet.getActiveBranch();
    expect(spyModel).toHaveBeenCalledTimes(1);
    expect(main.weightsSha256).toBe('3a5b6a4d3e3c5b8e8c414d90a43e319b27773c84895db2b7dfb7d6a78c236be7');
    expect(main.lastLogitsSnapshot[0]).toBe(-0.3432272672653198);
    expect(main.samplerRun.ess).toBeCloseTo(4.549793618614259, 12);
    expect(sDet.measureMemoryBytes()).toBe(960);
  } finally {
    spyModel.mockRestore(); spyDenoise.mockRestore(); spyMbe.mockRestore();
    spySample.mockRestore(); spyRunMbe.mockRestore(); spyRunSmp.mockRestore();
  }
});

it('tracks EDLM batch-equivalent NFE (33) separately from actual denoise (32) and serial Tower A (8) calls (#41)', async () => {
  const { runMiniSamplerBlock } = await import('../src/tt209m/miniEngine');
  for (const arm of ['arm1_rope', 'arm2_nope', 'case_b', 'arm3_dilution'] as const) {
    const res = runMiniSamplerBlock(arm, 'edlm_k8');
    expect(res.nfe).toBe(33);
    expect(res.denoiseCalls).toBe(32);
    expect(res.towerACalls).toBe(8);
  }
});

it('executes real 4 / 16 / 32 / 40 step live mini trajectories deterministically within << 12 MiB while preserving lazy boot', async () => {
  const {
    TT209M_MINI_DEFAULT_STEPS,
    TT209M_MINI_STEP_PRESETS,
    runMiniSamplerBlock,
    runMiniTrajectoryForArm,
  } = await import('../src/tt209m/miniEngine');
  const { TT209M_MINI_CONFIG } = await import('../src/tt209m/types');
  const { createTt209mGuidedTour } = await import('../src/tt209m/story/guidedTour');

  expect(TT209M_MINI_DEFAULT_STEPS).toBe(4);
  expect(TT209M_MINI_STEP_PRESETS).toEqual([4, 16, 32, 40]);

  // Lazy boot stays at 0 B
  const s = createTt209mSession();
  expect(s.measureMemoryBytes()).toBe(0);
  expect(s.peekMiniTrajectory()).toBeNull();

  // At 4 steps, trajectory tokens match static_t16 identically on every core arm
  for (const arm of ['arm1_rope', 'arm2_nope', 'arm3_dilution', 'case_b'] as const) {
    const traj4 = runMiniTrajectoryForArm(arm, 4, 7777);
    const stat = runMiniSamplerBlock(arm, 'static_t16', 7777);
    expect(traj4.totalSteps).toBe(4);
    expect(traj4.totalBlocks).toBe(1);
    expect(traj4.denoiseCalls).toBe(4);
    expect(traj4.towerACommitCalls).toBe(0);
    expect(traj4.generatedTokens).toEqual(stat.tokens);
    expect(traj4.steps).toHaveLength(4);
  }

  // 32 & 40 real multi-block steps across all 4 core arms with Tower A KV commits
  for (const steps of [32, 40] as const) {
    for (const arm of ['arm1_rope', 'arm2_nope', 'arm3_dilution', 'case_b'] as const) {
      const a = runMiniTrajectoryForArm(arm, steps, 12345);
      const b = runMiniTrajectoryForArm(arm, steps, 12345);
      expect(a).toEqual(b);
      expect(a.steps).toHaveLength(steps);
      expect(a.totalBlocks).toBe(steps / 4);
      expect(a.denoiseCalls).toBe(steps);
      expect(a.towerACommitCalls).toBe(steps / 4 - 1);
      expect(a.finalCacheLen).toBe(steps);
      expect(a.generatedTokens).toHaveLength(steps);
      expect(a.byteLength).toBeLessThan(4096);
      for (const tok of a.generatedTokens) {
        expect(Number.isInteger(tok)).toBe(true);
        expect(tok).toBeGreaterThanOrEqual(0);
        expect(tok).toBeLessThan(TT209M_MINI_CONFIG.vReal);
      }
      for (const frame of a.steps) {
        expect(Number.isFinite(frame.meanEntropy)).toBe(true);
        expect(Number.isFinite(frame.minEntropy)).toBe(true);
        expect(frame.sampledProb).toBeGreaterThan(0);
        expect(frame.sampledProb).toBeLessThanOrEqual(1);
      }
    }
  }

  // Session memory stays << 12 MiB even across 3 forked 40-step branches + tour snapshot
  const traj32 = s.runMiniTrajectory(32);
  expect(traj32.totalSteps).toBe(32);
  expect(s.peekMiniTrajectory()?.totalSteps).toBe(32);
  const traj40 = s.runMiniTrajectory(40);
  expect(traj40.totalSteps).toBe(40);
  expect(s.measureMemoryBytes()).toBeLessThan(4 * 1024);
  s.getActiveBranch(); // materializes 960 B forward logits alongside 1920 B trajectory = 2880 B (~2.81 KiB)
  expect(s.measureMemoryBytes()).toBe(960 + traj40.byteLength);
  expect(s.measureMemoryBytes()).toBeLessThan(4 * 1024);

  s.forkMiniBranch();
  s.runMiniTrajectory(40);
  s.forkMiniBranch();
  s.runMiniTrajectory(40);
  expect(s.measureMemoryBytes()).toBeLessThan(12 * 1024);
  expect(s.measureMemoryBytes()).toBeLessThan(TT209M_SESSION_RAM_CAP_BYTES);

  const tour = createTt209mGuidedTour();
  const snap = s.snapshot();
  tour.start({
    sessionState: s.getState(),
    workspace: snap,
    drawerOpen: true,
    drawerTab: 'sim',
    cameraPose: null,
  });
  expect(tour.getState().retainedLogitBytes).toBe(s.measureMemoryBytes());
  const restored = tour.exit()!;
  s.restore(restored.workspace!);
  expect(s.peekMiniTrajectory()?.totalSteps).toBe(40);

  // Rejects invalid step counts
  for (const bad of [0, -4, 1.5, 65, NaN]) {
    expect(() => runMiniTrajectoryForArm('arm3_dilution', bad)).toThrow();
  }
});
