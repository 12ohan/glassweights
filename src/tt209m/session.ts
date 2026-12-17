/**
 * Bounded Immutable CoW Session Store & Scientific Invariant Auditor for
 * Small TwoTower 209M (`src/tt209m/session.ts`).
 *
 * Strictly zero DOM, zero WebGL, zero Node built-ins, zero `Math.random()`.
 */

import { getTt209mSpec, gateErrors } from './dataLoader';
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

export interface MiniWorkspace {
  readonly state: Tt209mSessionState;
  readonly branches: readonly Tt209mMiniBranchState[];
  readonly sequence: number;
}

export function liveRollbackMatches(state: Tt209mSessionState, result?: MiniMbeRollbackCheckResult | null) {
  return state.mbeLiveSimMode && result?.armId === toCoreArm(state.activeArmId);
}

export interface TwoTower209mSession {
  snapshot(): MiniWorkspace;
  restore(workspace: MiniWorkspace): void;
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

export function toCoreArm(armId: Tt209mArmId): Tt209mCoreArmId {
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
  const samplerRun = runMiniSamplerBlock(armId, samplerKind, 7777 + stepCount, seed);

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

function normalizeState(base: Tt209mSessionState, patch: Partial<Tt209mSessionState>): Tt209mSessionState {
  const next = { ...base };
  for (const key of Object.keys(base) as (keyof Tt209mSessionState)[]) {
    const value = patch[key];
    if (value === undefined) continue;
    if (typeof value !== typeof base[key]) throw Error(`Invalid ${key}`);
    Object.assign(next, { [key]: value });
  }
  const enums = {
    viewId: ['macro', 'splicing', 'bridge_dct', 'mbe_rollback', 'repair', 'samplers', 'scoreboard'],
    activeArmId: ALL_ARM_IDS, compareArmId: ALL_ARM_IDS,
    divergenceRef: ['vsTowerA', 'vsTowerBInit'],
    niahCondition: ['contiguous', 'spliced_4x240', 'reordered_0to2'],
    bridgeSubmode: ['bridge', 'dct_d4'], mbePolicy: ['tiled', 'zero_right_slot'],
    mbeRollbackMode: ['exact', 'naive'], samplerKind: ['static_t16', 's2d2_reject_only', 'edlm_k8'],
  };
  for (const key of Object.keys(enums) as (keyof typeof enums)[]) {
    const choices: readonly string[] = enums[key];
    if (!choices.includes(next[key])) throw Error(`Invalid ${key}`);
  }
  if (!next.showBonusArms) {
    next.activeArmId = toCoreArm(next.activeArmId);
    next.compareArmId = toCoreArm(next.compareArmId);
  }
  if (next.activeArmId !== 'case_b') next.divergenceRef = 'vsTowerA';
  if (next.activeArmId === 'arm1_rope' || next.activeArmId === 'arm3_b32_mbe') next.mbePolicy = 'tiled';
  if (next.compareArmId === next.activeArmId) {
    next.compareArmId = next.activeArmId === 'arm1_rope' ? 'arm3_dilution' : 'arm1_rope';
  }
  const index = (key: 'selectedLayer' | 'e3aItemIdx' | 'e3aStep' | 'samplerBlockIdx', max: number) =>
    Number.isFinite(next[key]) ? Math.max(0, Math.min(max, Math.round(next[key]))) : base[key];
  return { ...next, selectedLayer: index('selectedLayer', 23), e3aStep: index('e3aStep', 15),
    e3aItemIdx: index('e3aItemIdx', 1) as 0 | 1, samplerBlockIdx: index('samplerBlockIdx', 15) };
}

export function createTt209mSession(
  initialState?: Partial<Tt209mSessionState>,
): TwoTower209mSession {
  const spec = getTt209mSpec();
  let state = normalizeState({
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
  }, initialState ?? {});
  if (state.activeBranchId !== 'b0') throw Error('Unknown initial branch');

  let branchSeq = 1;
  const branches: Tt209mMiniBranchState[] = [
    computeBranchEval(
      'b0',
      `Main (${toCoreArm(state.activeArmId)})`,
      toCoreArm(state.activeArmId),
      20261204,
      0,
      state.samplerKind,
    ),
  ];

  const getActiveBranch = (): Tt209mMiniBranchState => {
    const branch = branches.find(b => b.id === state.activeBranchId);
    if (!branch) throw Error('Unknown active branch');
    return branch;
  };

  const replaceActiveBranch = (next: Tt209mMiniBranchState): void => {
    const idx = branches.findIndex((b) => b.id === state.activeBranchId);
    if (idx >= 0) branches[idx] = next;
    else throw Error('Unknown active branch');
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
    snapshot: () => structuredClone({ state, branches, sequence: branchSeq }),
    restore(workspace) {
      const { state: saved, branches: next, sequence } = structuredClone(workspace);
      const normalized = normalizeState(state, saved);
      if (next.length > MAX_TT209M_BRANCHES || new Set(next.map(b => b.id)).size !== next.length ||
          !next.some(b => b.id === normalized.activeBranchId) || !Number.isSafeInteger(sequence) ||
          next.some(b => !/^b[0-9]+$/.test(b.id) || Number(b.id.slice(1)) >= sequence))
        throw Error('Invalid mini workspace');
      branches.splice(0, branches.length, ...next);
      state = normalized;
      branchSeq = sequence;
    },
    getSpec: () => spec,
    getState: () => ({ ...state }),
    patchState: (patch) => {
      const next = normalizeState(state, patch);
      if (!branches.some(b => b.id === next.activeBranchId)) throw Error('Unknown branch');
      state = next;
      return { ...state };
    },
    getVisibleArmIds: () => (state.showBonusArms ? ALL_ARM_IDS : CORE_ARM_IDS),
    getBranches: () => structuredClone(branches),
    getActiveBranch: () => structuredClone(getActiveBranch()),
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
      return structuredClone(next);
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
        return structuredClone(rebuilt.mbeRollback);
      }
      const res = runMiniMbeRollbackCheck(targetArm, cur.seed);
      replaceActiveBranch({ ...cur, mbeRollback: res });
      return structuredClone(res);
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
        return structuredClone(rebuilt.samplerRun);
      }
      const run = runMiniSamplerBlock(targetArm, kind, 7777 + cur.stepCount + 1, cur.seed);
      replaceActiveBranch({ ...cur, stepCount: cur.stepCount + 1, samplerRun: run });
      return structuredClone(run);
    },
    forkMiniBranch: () => {
      const cur = getActiveBranch();
      const newId = `b${branchSeq}`;
      const forked = computeBranchEval(
        newId,
        `Fork ${newId.slice(1)} (${cur.armId})`,
        cur.armId,
        cur.seed + (branchSeq + 1) * 17,
        cur.stepCount,
        state.samplerKind,
      );
      if (branches.length >= MAX_TT209M_BRANCHES) {
        branches.splice(branches.findIndex(b => b.id !== cur.id), 1);
      }
      branchSeq++;
      branches.push(forked);
      state = { ...state, activeBranchId: newId };
      return structuredClone(forked);
    },
    switchMiniBranch: (branchId) => {
      const found = branches.find((b) => b.id === branchId);
      if (!found) {
        throw Error('Unknown branch');
      }
      state = { ...state, activeBranchId: found.id };
      return structuredClone(found);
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
      const gate0MaxLogitDiff = traces?.gate0ParityProof?.verifiedMaxAbsLogitDiff ?? null;
      if (traces) errors.push(...gateErrors(spec, traces));
      return {
        ok: errors.length === 0,
        errors,
        allZeroByteDiff: spec.checkpoints.allZeroByteDiff,
        totalIntegrityErrors: spec.checkpoints.totalIntegrityErrors,
        exportedParamRatioPct: spec.zeroWeightRedistributionProof.exportedParamRatioPct,
        ledgerCount: spec.findingsLedger.count,
        tracesVerified: !!traces && errors.length === 0,
        gate0MaxLogitDiff,
        memoryBytes: memBytes,
        memoryWithin12MiB: memBytes <= TT209M_SESSION_RAM_CAP_BYTES,
      };
    },
  };
}
