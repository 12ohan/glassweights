/**
 * Bounded Immutable CoW Session Store & Scientific Invariant Auditor for
 * Small TwoTower 209M (`src/tt209m/session.ts`).
 *
 * Strictly zero DOM, zero WebGL, zero Node built-ins, zero `Math.random()`.
 */

import { getTt209mSpec } from './dataLoader';
import {
  createMiniModelForArm,
  denoiseSingleBlock,
  prefillPromptForMiniModel,
  runMiniMbeRollbackCheck,
  runMiniSamplerBlock,
  type MiniMbeRollbackCheckResult,
  type MiniSamplerRunResult,
} from './miniEngine';
import {
  ALL_ARM_IDS,
  CORE_ARM_IDS,
  TT209M_MINI_CONFIG,
  type Tt209mArmId,
  type Tt209mBridgeSubmode,
  type Tt209mCoreArmId,
  type Tt209mDivergenceRef,
  type Tt209mMbePolicy,
  type Tt209mMbeRollbackMode,
  type Tt209mNiahCondition,
  type Tt209mSamplerKind,
  type Tt209mSpecBundle,
  type Tt209mTracesBundle,
  type Tt209mViewId,
} from './types';

export const TT209M_SESSION_RAM_CAP_BYTES = 12 * 1024 * 1024;
export const MAX_TT209M_BRANCHES = 3;

export interface Tt209mMiniBranchState {
  readonly id: string;
  readonly label: string;
  readonly armId: Tt209mCoreArmId;
  readonly seed: number;
  readonly stepCount: number;
  readonly weightsSha256: string;
  readonly lastTop5Indices: readonly number[];
  readonly lastTop5Logits: readonly number[];
  readonly lastLogitsSnapshot: Float32Array;
  readonly mbeRollback: MiniMbeRollbackCheckResult;
  readonly samplerRun: MiniSamplerRunResult;
}

export interface Tt209mSessionState {
  readonly viewId: Tt209mViewId;
  readonly activeArmId: Tt209mArmId;
  readonly compareArmId: Tt209mArmId;
  readonly showBonusArms: boolean;
  readonly selectedLayer: number;
  readonly divergenceRef: Tt209mDivergenceRef;
  readonly niahCondition: Tt209mNiahCondition;
  readonly showE1bCompanion: boolean;
  readonly bridgeSubmode: Tt209mBridgeSubmode;
  readonly mbePolicy: Tt209mMbePolicy;
  readonly mbeRollbackMode: Tt209mMbeRollbackMode;
  readonly mbeLiveSimMode: boolean;
  readonly e3aItemIdx: 0 | 1;
  readonly e3aStep: number;
  readonly samplerKind: Tt209mSamplerKind;
  readonly samplerBlockIdx: number;
  readonly activeBranchId: string;
}

export interface Tt209mInvariantAudit {
  readonly ok: boolean;
  readonly errors: readonly string[];
  readonly allZeroByteDiff: boolean;
  readonly totalIntegrityErrors: number;
  readonly exportedParamRatioPct: number;
  readonly ledgerCount: number;
  readonly tracesVerified: boolean;
  readonly gate0MaxLogitDiff: number | null;
  readonly memoryBytes: number;
  readonly memoryWithin12MiB: boolean;
}

export interface TwoTower209mSession {
  getSpec(): Tt209mSpecBundle;
  getState(): Tt209mSessionState;
  patchState(patch: Partial<Tt209mSessionState>): Tt209mSessionState;
  getVisibleArmIds(): readonly Tt209mArmId[];
  getBranches(): readonly Tt209mMiniBranchState[];
  getActiveBranch(): Tt209mMiniBranchState;
  runMiniForward(armId?: Tt209mCoreArmId): Tt209mMiniBranchState;
  runMiniMbeCheck(armId?: Tt209mCoreArmId): MiniMbeRollbackCheckResult;
  runMiniSampler(
    samplerKind?: 'static_t16' | 's2d2_reject_only' | 'edlm_k8',
    armId?: Tt209mCoreArmId,
  ): MiniSamplerRunResult;
  forkMiniBranch(): Tt209mMiniBranchState;
  switchMiniBranch(branchId: string): Tt209mMiniBranchState;
  measureMemoryBytes(): number;
  assertTt209mInvariants(traces: Tt209mTracesBundle | null): Tt209mInvariantAudit;
}

function toCoreArm(armId: Tt209mArmId): Tt209mCoreArmId {
  if (armId === 'arm2_nope_option2c') return 'arm2_nope';
  if (armId === 'arm3_b32_mbe') return 'arm3_dilution';
  return armId;
}

function computeBranchEval(
  id: string,
  label: string,
  armId: Tt209mCoreArmId,
  seed: number,
  stepCount: number,
  samplerKind: 'static_t16' | 's2d2_reject_only' | 'edlm_k8',
): Tt209mMiniBranchState {
  const model = createMiniModelForArm(armId, seed);
  const promptIds = [3, 11, 27, 42];
  const blockIds = [12, TT209M_MINI_CONFIG.maskId, 29, TT209M_MINI_CONFIG.maskId];
  const { cache, anchorTok } = prefillPromptForMiniModel(model, promptIds);
  const logits = denoiseSingleBlock(model, blockIds, cache, {
    blockOffset: promptIds.length,
    blockSize: TT209M_MINI_CONFIG.blockSize,
    anchorTok,
  });

  // Top-5 at slot 0
  const { vReal } = TT209M_MINI_CONFIG;
  const idx = Array.from({ length: vReal }, (_, i) => i);
  idx.sort((a, b) => logits[b]! - logits[a]!);
  const top5Indices = idx.slice(0, 5);
  const top5Logits = top5Indices.map((i) => logits[i]!);

  const mbeRollback = runMiniMbeRollbackCheck(armId, seed);
  const samplerRun = runMiniSamplerBlock(armId, samplerKind, 7777 + stepCount);

  return {
    id,
    label,
    armId,
    seed,
    stepCount,
    weightsSha256: model.weightsDigestSha256,
    lastTop5Indices: top5Indices,
    lastTop5Logits: top5Logits,
    lastLogitsSnapshot: logits,
    mbeRollback,
    samplerRun,
  };
}

export function createTt209mSession(
  initialState?: Partial<Tt209mSessionState>,
): TwoTower209mSession {
  const spec = getTt209mSpec();
  let state: Tt209mSessionState = {
    viewId: 'macro',
    activeArmId: 'arm3_dilution',
    compareArmId: 'arm1_rope',
    showBonusArms: true,
    selectedLayer: 15,
    divergenceRef: 'vsTowerA',
    niahCondition: 'spliced_4x240',
    showE1bCompanion: false,
    bridgeSubmode: 'bridge',
    mbePolicy: 'tiled',
    mbeRollbackMode: 'exact',
    mbeLiveSimMode: false,
    e3aItemIdx: 0,
    e3aStep: 0,
    samplerKind: 'edlm_k8',
    samplerBlockIdx: 0,
    activeBranchId: 'b0',
    ...initialState,
  };

  let branchSeq = 1;
  const branches: Tt209mMiniBranchState[] = [
    computeBranchEval(
      'b0',
      'Main (Arm 3 Mini)',
      toCoreArm(state.activeArmId),
      20261204,
      0,
      state.samplerKind,
    ),
  ];

  const getActiveBranch = (): Tt209mMiniBranchState => {
    return branches.find((b) => b.id === state.activeBranchId) ?? branches[0]!;
  };

  const replaceActiveBranch = (next: Tt209mMiniBranchState): void => {
    const idx = branches.findIndex((b) => b.id === state.activeBranchId);
    if (idx >= 0) branches[idx] = next;
    else branches[0] = next;
  };

  const measureMemoryBytes = (): number => {
    const seen = new Set<ArrayBufferLike>();
    let total = 0;
    for (const b of branches) {
      const buf = b.lastLogitsSnapshot.buffer;
      if (!seen.has(buf)) {
        seen.add(buf);
        total += b.lastLogitsSnapshot.byteLength;
      }
    }
    return total;
  };

  return {
    getSpec: () => spec,
    getState: () => state,
    patchState: (patch) => {
      const nextLayer =
        patch.selectedLayer !== undefined
          ? Math.max(0, Math.min(23, Math.round(patch.selectedLayer)))
          : state.selectedLayer;
      const nextStep =
        patch.e3aStep !== undefined
          ? Math.max(0, Math.min(15, Math.round(patch.e3aStep)))
          : state.e3aStep;
      const nextBlock =
        patch.samplerBlockIdx !== undefined
          ? Math.max(0, Math.min(15, Math.round(patch.samplerBlockIdx)))
          : state.samplerBlockIdx;

      let nextShowBonus = patch.showBonusArms ?? state.showBonusArms;
      let nextActiveArm = patch.activeArmId ?? state.activeArmId;
      let nextCompareArm = patch.compareArmId ?? state.compareArmId;
      if (!nextShowBonus) {
        if (!CORE_ARM_IDS.includes(nextActiveArm as Tt209mCoreArmId)) {
          nextActiveArm = 'arm3_dilution';
        }
        if (!CORE_ARM_IDS.includes(nextCompareArm as Tt209mCoreArmId)) {
          nextCompareArm = 'arm1_rope';
        }
      }

      state = {
        ...state,
        ...patch,
        showBonusArms: nextShowBonus,
        activeArmId: nextActiveArm,
        compareArmId: nextCompareArm,
        selectedLayer: nextLayer,
        e3aStep: nextStep,
        samplerBlockIdx: nextBlock,
      };
      return state;
    },
    getVisibleArmIds: () => (state.showBonusArms ? ALL_ARM_IDS : CORE_ARM_IDS),
    getBranches: () => [...branches],
    getActiveBranch,
    runMiniForward: (armOverride) => {
      const cur = getActiveBranch();
      const targetArm = armOverride ?? toCoreArm(state.activeArmId);
      const next = computeBranchEval(
        cur.id,
        `Branch ${cur.id.slice(1)} (${targetArm})`,
        targetArm,
        cur.seed,
        cur.stepCount + 1,
        state.samplerKind,
      );
      replaceActiveBranch(next);
      return next;
    },
    runMiniMbeCheck: (armOverride) => {
      const cur = getActiveBranch();
      const targetArm = armOverride ?? toCoreArm(state.activeArmId);
      if (targetArm !== cur.armId) {
        const rebuilt = computeBranchEval(
          cur.id,
          `Branch ${cur.id.slice(1)} (${targetArm})`,
          targetArm,
          cur.seed,
          cur.stepCount + 1,
          state.samplerKind,
        );
        replaceActiveBranch(rebuilt);
        return rebuilt.mbeRollback;
      }
      const res = runMiniMbeRollbackCheck(targetArm, cur.seed);
      replaceActiveBranch({ ...cur, mbeRollback: res });
      return res;
    },
    runMiniSampler: (samplerKindOverride, armOverride) => {
      const cur = getActiveBranch();
      const targetArm = armOverride ?? toCoreArm(state.activeArmId);
      const kind = samplerKindOverride ?? state.samplerKind;
      if (targetArm !== cur.armId) {
        const rebuilt = computeBranchEval(
          cur.id,
          `Branch ${cur.id.slice(1)} (${targetArm})`,
          targetArm,
          cur.seed,
          cur.stepCount + 1,
          kind,
        );
        replaceActiveBranch(rebuilt);
        return rebuilt.samplerRun;
      }
      const run = runMiniSamplerBlock(targetArm, kind, 7777 + cur.stepCount + 1);
      replaceActiveBranch({ ...cur, stepCount: cur.stepCount + 1, samplerRun: run });
      return run;
    },
    forkMiniBranch: () => {
      const cur = getActiveBranch();
      if (branches.length >= MAX_TT209M_BRANCHES) {
        // Evict oldest non-active branch so total branches stay strictly <= MAX_TT209M_BRANCHES
        const evictIdx = branches.findIndex((b) => b.id !== cur.id);
        if (evictIdx >= 0) branches.splice(evictIdx, 1);
      }
      const newId = `b${branchSeq++}`;
      const forked = computeBranchEval(
        newId,
        `Fork ${newId.slice(1)} (${cur.armId})`,
        cur.armId,
        cur.seed + branchSeq * 17,
        cur.stepCount,
        state.samplerKind,
      );
      branches.push(forked);
      state = { ...state, activeBranchId: newId };
      return forked;
    },
    switchMiniBranch: (branchId) => {
      const found = branches.find((b) => b.id === branchId);
      if (!found) {
        return getActiveBranch();
      }
      state = { ...state, activeBranchId: found.id };
      return found;
    },
    measureMemoryBytes,
    assertTt209mInvariants: (traces) => {
      const errors: string[] = [];
      if (!spec.checkpoints.allZeroByteDiff || spec.checkpoints.totalIntegrityErrors !== 0) {
        errors.push('Checkpoint 0-byte-diff integrity audit failed.');
      }
      if (spec.zeroWeightRedistributionProof.rawCheckpointWeightsIncluded) {
        errors.push('rawCheckpointWeightsIncluded must be false.');
      }
      if (spec.zeroWeightRedistributionProof.exportedParamRatioPct >= 0.05) {
        errors.push('exportedParamRatioPct exceeds 0.05% ceiling.');
      }
      if (spec.findingsLedger.count !== 20 || spec.findingsLedger.entries.length !== 20) {
        errors.push('Expected 20 findingsLedger entries (TT1..TT20).');
      }
      const memBytes = measureMemoryBytes();
      if (memBytes > TT209M_SESSION_RAM_CAP_BYTES) {
        errors.push(`Mini workspace memory ${memBytes} exceeds 12 MiB cap.`);
      }
      let gate0MaxLogitDiff: number | null = null;
      if (traces) {
        gate0MaxLogitDiff = traces.gate0ParityProof.verifiedMaxAbsLogitDiff;
        if (gate0MaxLogitDiff !== 0.0) {
          errors.push(`Gate 0 max logit diff must be 0.0, got ${gate0MaxLogitDiff}`);
        }
        if (!traces.gate0ParityProof.cacheImmutabilitySha1Verified) {
          errors.push('Cache immutability SHA-1 invariant failed.');
        }
        if (!traces.gate0ParityProof.allArmsPassed) {
          errors.push('Gate 0 failed on one or more arms.');
        }
        if (traces.parityFixtureSha256 !== spec.provenance.companionFiles.parityFixtureSha256) {
          errors.push('Companion parityFixtureSha256 mismatch.');
        }
      }
      return {
        ok: errors.length === 0,
        errors,
        allZeroByteDiff: spec.checkpoints.allZeroByteDiff,
        totalIntegrityErrors: spec.checkpoints.totalIntegrityErrors,
        exportedParamRatioPct: spec.zeroWeightRedistributionProof.exportedParamRatioPct,
        ledgerCount: spec.findingsLedger.count,
        tracesVerified: traces !== null,
        gate0MaxLogitDiff,
        memoryBytes: memBytes,
        memoryWithin12MiB: memBytes <= TT209M_SESSION_RAM_CAP_BYTES,
      };
    },
  };
}
