import { describe, expect, it } from 'vitest';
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
