import { describe, expect, it, vi } from 'vitest';

import {
  assertKvSnapshotIntegrity,
  createDefaultDiffusionModel,
  createDiffusionSession,
  DIFFUSION_MINI_CONFIG,
  KvIntegrityError,
  KvProvenanceMismatchError,
  runDiffusionExecution,
  runDiffusionForwardPass,
  verifyKvSnapshotIntegrity,
  type DiffusionExecutionMode,
} from '../src/diffusion';
import { assertBitExactFiniteArray } from './helpers/parityAssert';

describe('DiffusionSession — Step-by-Step Parity, Copy-on-Step Branching, Provenance & 0-ULP Reconstruction', () => {
  const model = createDefaultDiffusionModel();
  const prompt = [0, 1, 2, 3, 4, 5, 6, 7];

  it('matches runDiffusionExecution at 0-ULP across all 4 modes + dlm causalContext=false', () => {
    const cases: Array<{
      readonly label: string;
      readonly mode: DiffusionExecutionMode;
      readonly causalContext: boolean;
      readonly temperature: number;
      readonly samplerAThreshold: number | null;
      readonly maxNewTokens: number;
    }> = [
      { label: 'ar-t0', mode: 'ar', causalContext: true, temperature: 0, samplerAThreshold: null, maxNewTokens: 8 },
      { label: 'dlm-causal-t0', mode: 'dlm', causalContext: true, temperature: 0, samplerAThreshold: 0.22, maxNewTokens: 8 },
      { label: 'dlm-bidir-t0', mode: 'dlm', causalContext: false, temperature: 0, samplerAThreshold: null, maxNewTokens: 8 },
      { label: 'spec-t0', mode: 'linear_spec', causalContext: true, temperature: 0, samplerAThreshold: null, maxNewTokens: 8 },
      { label: 'spec-lora-t07', mode: 'linear_spec_lora', causalContext: true, temperature: 0.7, samplerAThreshold: null, maxNewTokens: 8 },
    ];

    for (const c of cases) {
      const exec = runDiffusionExecution(model, {
        mode: c.mode,
        causalContext: c.causalContext,
        promptTokenIds: prompt,
        blockLength: 4,
        maxNewTokens: c.maxNewTokens,
        temperature: c.temperature,
        samplerAThreshold: c.samplerAThreshold,
        samplerBThreshold: 0.0,
        samplingSeed: 0x4e4c4453,
      });

      const session = createDiffusionSession(model, {
        promptTokenIds: prompt,
        config: {
          mode: c.mode,
          causalContext: c.causalContext,
          blockLength: 4,
          maxNewTokens: c.maxNewTokens,
          temperature: c.temperature,
          samplerAThreshold: c.samplerAThreshold,
          samplerBThreshold: 0.0,
          samplingSeed: 0x4e4c4453,
        },
      });
      const records = session.runToCompletion();
      const tip = records[records.length - 1]!;

      expect(Array.from(tip.generatedTokenIds), `${c.label}.tokens`).toEqual(
        Array.from(exec.generatedTokenIds),
      );
      expect(tip.lifecyclePhase, `${c.label}.phase`).toBe(exec.lifecyclePhase);
      expect(tip.kvMaskProvenance, `${c.label}.prov`).toBe(exec.kvMaskProvenance);
      expect(tip.counters, `${c.label}.counters`).toEqual(exec.counters);
      expect(tip.kvSnapshot.seqLen, `${c.label}.kvLen`).toBe(exec.finalKvSnapshot.seqLen);

      for (let pos = 0; pos < exec.finalKvSnapshot.seqLen; pos++) {
        assertBitExactFiniteArray(
          tip.kvSnapshot.slabs[pos]!.k,
          exec.finalKvSnapshot.slabs[pos]!.k,
          `${c.label}.slab${pos}.k`,
        );
        assertBitExactFiniteArray(
          tip.kvSnapshot.slabs[pos]!.v,
          exec.finalKvSnapshot.slabs[pos]!.v,
          `${c.label}.slab${pos}.v`,
        );
      }
    }
  });

  it('supports copy-on-step branching, non-retroactive updateConfig, seekRecord, stepBack, stepForward, deleteBranch, and reset', () => {
    const session = createDiffusionSession(model, {
      promptTokenIds: prompt,
      config: { mode: 'ar', maxNewTokens: 10, temperature: 0 },
    });

    const r0 = session.step(); // prefill (1 token)
    const r1 = session.step(); // ar_step (2 tokens)
    const r2 = session.step(); // ar_step (3 tokens)
    const r3 = session.step(); // ar_step (4 tokens)
    expect(session.getBranches().length).toBe(1);
    const branch1Id = session.getState().activeBranchId;

    // Seek back to r1 and verify stepBack / stepForward navigation
    const back = session.stepBack();
    expect(back?.recordId).toBe(r2.recordId);
    const fwd = session.stepForward();
    expect(fwd?.recordId).toBe(r3.recordId);
    expect(session.stepForward()).toBeNull();

    const rewound = session.seekRecord(r1.recordId);
    expect(rewound.recordId).toBe(r1.recordId);
    expect(session.stepBack()?.recordId).toBe(r0.recordId);
    session.seekRecord(r1.recordId);

    // Non-retroactive updateConfig and copy-on-step fork into linear_spec_lora
    session.updateConfig({ mode: 'linear_spec_lora', blockLength: 4, maxNewTokens: 12 });
    const forkedStep = session.step();
    expect(session.getBranches().length).toBe(2);
    expect(forkedStep.branchId).not.toBe(branch1Id);
    expect(forkedStep.parentRecordId).toBe(r1.recordId);
    expect(forkedStep.kind).toBe('spec_cycle');

    // Original branch records & configAtStep remain untouched (non-retroactive)
    expect(session.getRecord(r2.recordId)!.configAtStep.mode).toBe('ar');
    expect(session.getRecord(r3.recordId)!.configAtStep.mode).toBe('ar');

    // Structural KV prefix sharing: prefix slabs [0..r1.kvSnapshot.seqLen-1] share identical ArrayBuffers
    for (let pos = 0; pos < r1.kvSnapshot.seqLen; pos++) {
      expect(forkedStep.kvSnapshot.slabs[pos]).toBe(r1.kvSnapshot.slabs[pos]);
      expect(forkedStep.kvSnapshot.slabs[pos]!.k.buffer).toBe(r1.kvSnapshot.slabs[pos]!.k.buffer);
    }

    // deleteBranch cannot delete the last remaining branch; deletes branch1 cleanly
    expect(session.deleteBranch(branch1Id)).toBe(true);
    expect(session.getBranches().length).toBe(1);
    expect(session.getRecord(r2.recordId)).toBeNull();
    expect(session.getRecord(r3.recordId)).toBeNull();
    expect(session.deleteBranch(session.getState().activeBranchId)).toBe(false);

    // reset clears tree and starts fresh
    session.reset([1, 2, 3, 4], { mode: 'dlm', causalContext: true, blockLength: 4 });
    expect(session.getActiveRecord()).toBeNull();
    expect(session.getBranches().length).toBe(1);
    expect(session.getState().records.size).toBe(0);
    const freshPrefill = session.step();
    expect(freshPrefill.kvSnapshot.seqLen).toBe(4);
  });

  it('enforces kvMaskProvenance on cross-mode switch unless allowExplicitRePrefill=true', () => {
    const session = createDiffusionSession(model, {
      promptTokenIds: prompt,
      config: { mode: 'dlm', causalContext: false, blockLength: 4, maxNewTokens: 8 },
    });

    const prefill = session.step();
    expect(prefill.kvMaskProvenance).toBe('block_bidirectional');
    const blk0 = session.step();
    expect(blk0.kvMaskProvenance).toBe('block_bidirectional');
    expect(blk0.kvSnapshot.seqLen).toBe(12);

    // Switching directly from block_bidirectional -> token_causal throws KvProvenanceMismatchError
    expect(() => session.updateConfig({ mode: 'ar' })).toThrow(KvProvenanceMismatchError);
    expect(() => session.updateConfig({ mode: 'linear_spec_lora' })).toThrow(
      KvProvenanceMismatchError,
    );
    expect(() => session.updateConfig({ causalContext: true })).toThrow(
      KvProvenanceMismatchError,
    );

    // Explicit re-prefill succeeds and cleanly re-prefills all 12 committed tokens under causal attention
    session.updateConfig({ mode: 'ar', allowExplicitRePrefill: true, maxNewTokens: 12 });
    const rePrefill = session.getActiveRecord()!;
    expect(rePrefill.kind).toBe('prefill');
    expect(rePrefill.kvMaskProvenance).toBe('token_causal');
    expect(rePrefill.kvSnapshot.seqLen).toBe(12);
    expect(rePrefill.guardFlags.warnings.some((w) => w.includes('Explicit re-prefill'))).toBe(true);

    // Subsequent AR step succeeds cleanly with causal KV
    const nextAr = session.step();
    expect(nextAr.kind).toBe('ar_step');
    expect(nextAr.kvMaskProvenance).toBe('token_causal');
  });

  it('includes already-emitted pendingSeedToken on token_causal -> block_bidirectional re-prefill when under kvCapacity and stays aligned at capacity', () => {
    // Subcase A: below kvCapacity -> pendingSeedToken is folded into bidirectional re-prefill
    const sessionUnderCap = createDiffusionSession(model, {
      promptTokenIds: prompt,
      config: { mode: 'ar', maxNewTokens: 12, temperature: 0 },
    });
    const arPrefill = sessionUnderCap.step();
    const arStep1 = sessionUnderCap.step();
    expect(arPrefill.kvSnapshot.seqLen).toBe(8);
    expect(arStep1.kvSnapshot.seqLen).toBe(9);
    expect(arStep1.generatedTokenIds.length).toBe(2);
    expect(arStep1.pendingSeedToken).not.toBeNull();
    const pendingSeed = arStep1.pendingSeedToken!;

    sessionUnderCap.updateConfig({
      mode: 'dlm',
      causalContext: false,
      blockLength: 4,
      allowExplicitRePrefill: true,
    });
    const bidirRePrefill = sessionUnderCap.getActiveRecord()!;
    expect(bidirRePrefill.kind).toBe('prefill');
    expect(bidirRePrefill.kvMaskProvenance).toBe('block_bidirectional');
    expect(bidirRePrefill.kvSnapshot.seqLen).toBe(10); // 8 prompt + 2 generated (incl. pendingSeed)
    expect(bidirRePrefill.kvSnapshot.committedTokenIds[9]).toBe(pendingSeed);
    expect(prompt.length + bidirRePrefill.generatedTokenIds.length).toBe(
      bidirRePrefill.kvSnapshot.seqLen,
    );

    // Subcase B: at kvCapacity -> generatedTokenIds trims to match committed KV without overflow
    const sessionAtCap = createDiffusionSession(model, {
      promptTokenIds: prompt,
      bounds: { kvCapacity: 10 },
      config: { mode: 'ar', maxNewTokens: 12, temperature: 0 },
    });
    sessionAtCap.step(); // prefill: seqLen=8, gen=1
    sessionAtCap.step(); // ar_step: seqLen=9, gen=2
    const atCapAr = sessionAtCap.step(); // ar_step: seqLen=10 (full kvCapacity), gen=3 (pendingSeed uncached)
    expect(atCapAr.kvSnapshot.seqLen).toBe(10);
    expect(atCapAr.generatedTokenIds.length).toBe(3);

    sessionAtCap.updateConfig({
      mode: 'dlm',
      causalContext: false,
      blockLength: 4,
      allowExplicitRePrefill: true,
    });
    const cappedRePrefill = sessionAtCap.getActiveRecord()!;
    expect(cappedRePrefill.kvMaskProvenance).toBe('block_bidirectional');
    expect(cappedRePrefill.kvSnapshot.seqLen).toBe(10);
    expect(prompt.length + cappedRePrefill.generatedTokenIds.length).toBe(
      cappedRePrefill.kvSnapshot.seqLen,
    );
    expect(
      cappedRePrefill.guardFlags.warnings.some((w) => w.includes('omitted at kvCapacity')),
    ).toBe(true);
  });

  it('detects single-float KV slab tampering via verifyKvSnapshotIntegrity & assertKvSnapshotIntegrity', () => {
    const session = createDiffusionSession(model, {
      promptTokenIds: prompt,
      config: { mode: 'ar', maxNewTokens: 4, temperature: 0 },
    });
    const rec = session.step();
    expect(verifyKvSnapshotIntegrity(rec.kvSnapshot)).toEqual({ valid: true, reason: null });
    assertKvSnapshotIntegrity(rec.kvSnapshot);

    // Tamper a single float in a cloned slab buffer and verify rejection
    const tamperedK = rec.kvSnapshot.slabs[3]!.k.slice();
    tamperedK[17] = tamperedK[17]! + 1e-4;
    const tamperedSlab = { ...rec.kvSnapshot.slabs[3]!, k: tamperedK };
    const tamperedSlabs = rec.kvSnapshot.slabs.slice();
    tamperedSlabs[3] = tamperedSlab;
    const tamperedSnapshot = { ...rec.kvSnapshot, slabs: tamperedSlabs };

    const check = verifyKvSnapshotIntegrity(tamperedSnapshot);
    expect(check.valid).toBe(false);
    expect(check.reason).toContain('Slab 3 digest mismatch');
    expect(() => assertKvSnapshotIntegrity(tamperedSnapshot)).toThrow(KvIntegrityError);

    // Also detect in-place mutation of v on an isolated slab clone
    const tamperedV = rec.kvSnapshot.slabs[0]!.v.slice();
    tamperedV[0] = -tamperedV[0]!;
    const tamperedSnapshotV = {
      ...rec.kvSnapshot,
      slabs: [{ ...rec.kvSnapshot.slabs[0]!, v: tamperedV }, ...rec.kvSnapshot.slabs.slice(1)],
    };
    expect(() => assertKvSnapshotIntegrity(tamperedSnapshotV)).toThrow(KvIntegrityError);
  });

  it('reconstructs non-eager layer traces (1..18, 20..38) and historical spec cropped suffix KVs at 0-ULP', () => {
    const session = createDiffusionSession(model, {
      promptTokenIds: prompt,
      config: { mode: 'linear_spec_lora', blockLength: 4, maxNewTokens: 10, temperature: 0 },
    });

    const prefill = session.step(); // seqLen = 8
    const cycle0 = session.step();  // spec_cycle 0 (croppedSuffixLen > 0)
    expect(cycle0.kind).toBe('spec_cycle');
    expect(cycle0.cropProvenance!.croppedSuffixLen).toBeGreaterThan(0);

    // While cycle0 is active, eagerLayerTraces holds [0, 19, 39] and activeCroppedSuffixSlabs is populated
    expect(Array.from(cycle0.eagerLayerTraces.keys()).sort((a, b) => a - b)).toEqual([0, 19, 39]);
    expect(cycle0.activeCroppedSuffixSlabs).not.toBeNull();
    const expectedSuffixSlabs = cycle0.activeCroppedSuffixSlabs!.map((s) => ({
      position: s.position,
      tokenId: s.tokenId,
      k: s.k.slice(),
      v: s.v.slice(),
      slabDigest: s.slabDigest,
    }));

    // Step to cycle1 -> cycle0 eager traces & activeCroppedSuffixSlabs must be evicted!
    const cycle1 = session.step();
    expect(cycle1.kind).toBe('spec_cycle');
    const evictedCycle0 = session.getRecord(cycle0.recordId)!;
    expect(evictedCycle0.eagerLayerTraces.size).toBe(0);
    expect(evictedCycle0.activeCroppedSuffixSlabs).toBeNull();

    // 0-ULP lazy layer trace reconstruction for non-eager layers [1, 18, 20, 38] vs full eager forward pass
    const fullVerifyEager = runDiffusionForwardPass(model, {
      tokenIds: cycle0.specMeta!.draftedBlockTokens,
      maskMode: 'causal',
      loraEnabled: false,
      useCache: true,
      pastKvs: prefill.kvSnapshot.slabs.length > 0
        ? Array.from({ length: DIFFUSION_MINI_CONFIG.numLayers }, (_, l) => ({
            k: Float32Array.from(
              prefill.kvSnapshot.slabs.flatMap((slab) => Array.from(slab.k.subarray(l * 64, (l + 1) * 64))),
            ),
            v: Float32Array.from(
              prefill.kvSnapshot.slabs.flatMap((slab) => Array.from(slab.v.subarray(l * 64, (l + 1) * 64))),
            ),
            seqLen: prefill.kvSnapshot.seqLen,
          }))
        : null,
    });

    for (const layerIdx of [1, 18, 20, 38]) {
      const reconstructed = session.reconstructLayerTrace(cycle0.recordId, layerIdx);
      const eager = fullVerifyEager.layerTraces.get(layerIdx)!;
      assertBitExactFiniteArray(reconstructed.inputNorm, eager.inputNorm, `lazyL${layerIdx}.inputNorm`);
      assertBitExactFiniteArray(reconstructed.attention.qScaled, eager.attention.qScaled, `lazyL${layerIdx}.qScaled`);
      assertBitExactFiniteArray(reconstructed.attention.probs, eager.attention.probs, `lazyL${layerIdx}.probs`);
      assertBitExactFiniteArray(reconstructed.attention.output, eager.attention.output, `lazyL${layerIdx}.attnOut`);
      assertBitExactFiniteArray(reconstructed.swiglu.output, eager.swiglu.output, `lazyL${layerIdx}.swigluOut`);
      assertBitExactFiniteArray(reconstructed.output, eager.output, `lazyL${layerIdx}.output`);
    }

    // 0-ULP lazy cropped-suffix reconstruction on historical cycle0 after eviction
    const rebuiltSuffix = session.reconstructSpecCroppedSuffixKvs(cycle0.recordId);
    expect(rebuiltSuffix.length).toBe(expectedSuffixSlabs.length);
    for (let i = 0; i < rebuiltSuffix.length; i++) {
      expect(rebuiltSuffix[i]!.position).toBe(expectedSuffixSlabs[i]!.position);
      expect(rebuiltSuffix[i]!.tokenId).toBe(expectedSuffixSlabs[i]!.tokenId);
      expect(rebuiltSuffix[i]!.slabDigest).toBe(expectedSuffixSlabs[i]!.slabDigest);
      assertBitExactFiniteArray(rebuiltSuffix[i]!.k, expectedSuffixSlabs[i]!.k, `lazySuffix[${i}].k`);
      assertBitExactFiniteArray(rebuiltSuffix[i]!.v, expectedSuffixSlabs[i]!.v, `lazySuffix[${i}].v`);
    }

    // Seeking back to cycle0 rehydrates activeCroppedSuffixSlabs & eagerLayerTraces
    const rehydrated = session.seekRecord(cycle0.recordId);
    expect(rehydrated.eagerLayerTraces.size).toBe(3);
    expect(rehydrated.activeCroppedSuffixSlabs?.length).toBe(expectedSuffixSlabs.length);
    expect(session.getRecord(cycle1.recordId)!.eagerLayerTraces.size).toBe(0);
    expect(session.getRecord(cycle1.recordId)!.activeCroppedSuffixSlabs).toBeNull();
  });
});

import { resolveDiffusionSessionContext } from '../src/diffusion/scene/provenance';

describe('transactional history', () => {
  const m = createDefaultDiffusionModel();
  it('retains shared nodes on live lanes through explicit and LRU deletion', () => {
    const s = createDiffusionSession(m, {bounds:{maxBranches:3}});
    const root = s.step();
    s.step();
    for (let i=0;i<3;i++) {
      s.seekRecord(root.recordId);
      s.step();
    }
    expect(s.getBranches().map(b => b.branchId)).toEqual(['branch-2','branch-3','branch-4']);
    s.seekRecord(root.recordId, 'branch-3');
    expect(resolveDiffusionSessionContext(s).branchId).toBe('branch-3');
    s.deleteBranch('branch-2');
    expect(s.stepForward()!.branchId).toBe('branch-3');
    s.stepBack();
    expect(s.getActiveRecord()!.branchId).toBe('branch-1');
    for (const lane of s.getBranches()) {
      expect(lane.parentBranchId).toBe(lane.branchId === 'branch-4' ? 'branch-3' : null);
      for (const id of lane.recordIds) expect(resolveDiffusionSessionContext(s,id)).toBeDefined();
    }
  });

  it('publishes no failed reset or injected re-prefill; preserves RNG and ordinals', () => {
    const options = {config: {temperature:1, samplingSeed:101}};
    const s = createDiffusionSession(m, options);
    const other = createDiffusionSession(m, options);
    s.step(); other.step();
    const before = s.getState();
    const bidir = {mode:'dlm' as const, causalContext:false, allowExplicitRePrefill:true};
    expect(() => s.reset([],bidir)).toThrow();
    expect(s.getState()).toEqual(before);
    const fail = vi.spyOn(Object.getPrototypeOf(s), 'measureMemory').mockImplementationOnce(() => { throw Error('injected'); });
    expect(() => s.updateConfig(bidir)).toThrow('injected');
    fail.mockRestore();
    expect(s.getState()).toEqual(before);
    const result = s.step(), expected = other.step();
    expect(result.recordId).toEqual(expected.recordId);
    expect(result.prngStateAfter).toEqual(expected.prngStateAfter);
    expect(result.generatedTokenIds).toEqual(expected.generatedTokenIds);
    s.updateConfig(bidir);
    expect(s.updateConfig({mode:'ar',allowExplicitRePrefill:true}).causalContext).toBe(true);
  });
});

describe('seed and limit boundaries', () => {
  const m=createDefaultDiffusionModel();
  it('Gen16 switches fold once; raising the limit samples the full committed prefix', () => {
    const s=createDiffusionSession(m);
    s.runToCompletion();
    const tokens=s.getActiveRecord()!.generatedTokenIds;
    expect(tokens.length).toBe(16);
    for(const mode of ['dlm','ar'] as const) {
      s.updateConfig({mode,causalContext:false,allowExplicitRePrefill:true});
      expect(s.step().lifecyclePhase).toBe('completed_max_tokens');
      expect(s.step().generatedTokenIds).toEqual(tokens);
    }
    s.updateConfig({maxNewTokens:17});
    const resumed=s.step();
    expect(resumed.kvSnapshot.seqLen).toBe(24);
    expect([...resumed.generatedTokenIds]).toEqual([...runDiffusionExecution(m,{mode:'ar',maxNewTokens:17,promptTokenIds:[0,1,2,3,4,5,6,7]}).generatedTokenIds]);
  });
  for (const mode of ['ar','linear_spec'] as const) {
    it(mode+' un-emitted seed before capacity, no duplicate on resume', () => {
      for (const id of [5,33]) {
        const s=createDiffusionSession(m,{bounds:{kvCapacity:id===33?8:32},config:{mode:'dlm',temperature:1,maxNewTokens:1}});
        const p=runDiffusionForwardPass(m,{tokenIds:[0,1,2,3,4,5,6,7],maskMode:'causal',loraEnabled:false,useCache:false}).probs.slice(-36);
        const root=s.step({prefillUniform:p.slice(0,id).reduce((a,b)=>a+b,0)+p[id]/2});
        s.updateConfig({mode,temperature:0});
        const r=s.step();
        expect([...r.generatedTokenIds]).toEqual([id]);
        expect(r.kvSnapshot.seqLen).toBe(8);
        expect(r.lifecyclePhase).toBe(id===33?'completed_eos':'completed_max_tokens');
        expect(r.prngStateAfter).toEqual(root.prngStateAfter);
        s.updateConfig({maxNewTokens:2});
        expect(s.step().generatedTokenIds.length).toBe(id===33?1:2);
      }
    });
  }
});

describe('Diffusion polish regressions (budget-cropped EOS, maxRecords=1 return ref, includesPrefill readout)', () => {
  it('clears firstEosOffset and trailingMasksAfterEosCount when maxEmissions crops before matched EOS', async () => {
    const { runLinearSpecCycle } = await import('../src/diffusion/speculative');
    const { appendNewKvsToSnapshot, createEmptyKvSnapshot } = await import('../src/diffusion/kvCache');
    const m = createDefaultDiffusionModel();
    const promptTokens = [1, 2, 3, 4];
    const pref = runDiffusionForwardPass(m, {
      tokenIds: promptTokens,
      maskMode: 'causal',
      loraEnabled: false,
      useCache: true,
    });
    const kvSnap = appendNewKvsToSnapshot(
      createEmptyKvSnapshot('token_causal', 32),
      pref.newKvs,
      promptTokens,
      'token_causal',
    );
    const seed = 5;
    // Construct a draft whose slot 1 matches causal verify greedy token and slot 2 is EOS (33),
    // and use verify logits from an actual pass or choose verify via greedy argmax of seed -> tok1 -> EOS.
    // Even cleaner: run verify on [5, tok1, 33, 32, 9, 9, 9, 9] with temperature=1 & explicitVerifyUniforms
    // targeting tok1 at pos 0, EOS (33) at pos 1, and MASK (32) at pos 2!
    const V = m.config.vocabSize;
    const draftTokens = [seed, 7, 33, 32, 9, 9, 9, 9];
    const verifyPass = runDiffusionForwardPass(m, {
      tokenIds: draftTokens,
      maskMode: 'causal',
      pastKvs: pref.newKvs,
      loraEnabled: false,
      useCache: false,
    });
    // Pick exact CDF midpoints for verifyTargets = [7, 33, 32, 9, 9, 9, 9, 4] at T=1
    const verifyTargets = [7, 33, 32, 9, 9, 9, 9, 4];
    const verifyUniforms = Float64Array.from(verifyTargets, (target, pos) => {
      const row = verifyPass.probs.subarray(pos * V, (pos + 1) * V);
      let cdf = 0;
      for (let id = 0; id < target; id++) cdf += row[id]!;
      return Math.min(1 - 1e-12, cdf + row[target]! * 0.5);
    });
    const draftLogits = new Float32Array(draftTokens.length * V).fill(-10);
    draftTokens.forEach((tok, i) => { draftLogits[i * V + tok] = 10; });
    const cycle = runLinearSpecCycle(m, {
      kvSnapshot: kvSnap,
      seedToken: seed,
      blockLength: 8,
      maxEmissions: 1,
      loraEnabled: false,
      samplerBConfig: { temperature: 0, threshold: 0 },
      verifyTemperature: 1,
      explicitVerifyUniforms: verifyUniforms,
      overrideDraftForward: (blk) => ({
        ...verifyPass,
        tokenIds: Int32Array.from(blk),
        seqLen: blk.length,
        logits: draftLogits,
      }),
    });
    expect(cycle.lifecyclePhase).toBe('completed_max_tokens');
    expect(cycle.eosHit).toBe(false);
    expect(cycle.cropProvenance.firstEosOffset).toBeNull();
    expect(cycle.guardFlags.trailingMasksAfterEosCount).toBe(0);
  });

  it('returns the post-eviction active record reference from step() when maxRecords=1', () => {
    const s = createDiffusionSession(createDefaultDiffusionModel(), { bounds: { maxRecords: 1 } });
    s.step();
    const r2 = s.step();
    expect(r2).toBe(s.getActiveRecord());
    expect(r2.parentRecordId).toBeNull();
  });

  it('forwards includesPrefill=false through buildDiffusionArchReadouts', async () => {
    const { buildDiffusionArchReadouts } = await import('../src/diffusion/archReadouts');
    const s = createDiffusionSession(createDefaultDiffusionModel());
    s.step();
    const bundle = buildDiffusionArchReadouts({
      mode: 'dlm',
      causalContext: true,
      counters: { actualForwardPasses: 4, decodeForwardPasses: 4, referenceMethodNfe: 4 },
      generatedTokens: 4,
      includesPrefill: false,
      memoryReport: s.measureMemory(),
    });
    expect(bundle.nfeTpf.methodNote).not.toContain('includes prefill (+1)');
  });
});
