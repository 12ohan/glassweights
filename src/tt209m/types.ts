/**
 * Canonical Headless Types, Constants & Hygiene Helpers for
 * Small TwoTower 209M (4+2 Arms) (`src/tt209m/types.ts`).
 *
 * Strictly zero DOM, zero WebGL, zero Node built-ins, zero ambient RNG.
 */

export type Tt209mCoreArmId = 'arm1_rope' | 'arm2_nope' | 'arm3_dilution' | 'case_b';
export type Tt209mBonusArmId = 'arm2_nope_option2c' | 'arm3_b32_mbe';
export type Tt209mArmId = Tt209mCoreArmId | Tt209mBonusArmId;

export const CORE_ARM_IDS: readonly Tt209mCoreArmId[] = Object.freeze([
  'arm1_rope',
  'arm2_nope',
  'arm3_dilution',
  'case_b',
]);

export const BONUS_ARM_IDS: readonly Tt209mBonusArmId[] = Object.freeze([
  'arm2_nope_option2c',
  'arm3_b32_mbe',
]);

export const ALL_ARM_IDS: readonly Tt209mArmId[] = Object.freeze([
  ...CORE_ARM_IDS,
  ...BONUS_ARM_IDS,
]);

export type Tt209mSpatial3DViewId = 'macro' | 'splicing' | 'bridge_dct' | 'mbe_rollback';
export type Tt209mNative2DViewId = 'repair' | 'samplers' | 'scoreboard';
export type Tt209mViewId = Tt209mSpatial3DViewId | Tt209mNative2DViewId;

export type Tt209mDivergenceRef = 'vsTowerA' | 'vsTowerBInit';
export type Tt209mNiahCondition = 'contiguous' | 'spliced_4x240' | 'reordered_0to2';
export type Tt209mBridgeSubmode = 'bridge' | 'dct_d4';
export type Tt209mMbePolicy = 'tiled' | 'zero_right_slot';
export type Tt209mMbeRollbackMode = 'exact' | 'naive';
export type Tt209mSamplerKind = 'static_t16' | 's2d2_reject_only' | 'edlm_k8';

export type Tt209mEpistemicBadge = 'T1' | 'T2' | 'T3' | 'T4' | 'EXPLORATORY';

export interface Tt209mMiniConfig {
  readonly dModel: number;
  readonly nHeads: number;
  readonly headDim: number;
  readonly ffnHidden: number;
  readonly blockSize: number;
  readonly mbeWindowSize: number;
  readonly bridgeRank: number;
  readonly vocabSize: number;
  readonly vReal: number;
  readonly eotId: number;
  readonly maskId: number;
  readonly nLayers: number;
}

export const TT209M_MINI_CONFIG: Tt209mMiniConfig = Object.freeze({
  dModel: 16,
  nHeads: 4,
  headDim: 4,
  ffnHidden: 48,
  blockSize: 4,
  mbeWindowSize: 8,
  bridgeRank: 4,
  vocabSize: 64,
  vReal: 60,
  eotId: 59,
  maskId: 60,
  nLayers: 2,
});

// ---------------------------------------------------------------------------
// JSON Artifact Schemas (`spec_and_telemetry.json` & `traces.json`)
// ---------------------------------------------------------------------------

export interface FlatTensorSummary {
  readonly min: number;
  readonly max: number;
  readonly mean: number;
  readonly std: number;
}

export interface FlatTensor2D {
  readonly shape: readonly [number, number];
  readonly layout: string;
  readonly dtype: string;
  readonly values: readonly number[];
  readonly summary?: FlatTensorSummary;
}

export interface FlatTensor3D {
  readonly shape: readonly [number, number, number];
  readonly layout: string;
  readonly dtype: string;
  readonly values: readonly number[];
  readonly summary?: FlatTensorSummary;
}

export interface SymMatrixPacked {
  readonly order: number;
  readonly diagonal: number | readonly number[];
  readonly layout: string;
  readonly dtype: string;
  readonly values: readonly number[];
}

export interface DualUnitBytes {
  readonly bytes: number;
  readonly siMB: number;
  readonly iecMiB: number;
}

export interface Tt209mArmSpec {
  readonly armId: Tt209mArmId;
  readonly tier: 'core' | 'bonus';
  readonly displayName: string;
  readonly shortLabel: string;
  readonly towerABackboneId: 'softmax_rope' | 'softmax_nope' | 'dilution_nope';
  readonly towerBInitBackboneId: 'softmax_rope' | 'softmax_nope' | 'dilution_nope';
  readonly heterogeneousPair: boolean;
  readonly logitMode: 'unshifted' | 'option2c';
  readonly dilutionMode: 'd0' | 'd4';
  readonly slotMode: 'none' | 'dct_resid';
  readonly bridgeMode: 'none' | 'b2_r64_d4';
  readonly bridgeRank: number;
  readonly maxBlockSize: number;
  readonly splicingMode: string;
  readonly towerBExactParams: number;
  readonly dualTowerTotalParams: number;
  readonly dualTowerRuntimeBf16Bytes: DualUnitBytes;
}

export interface Tt209mRoyerBackbone {
  readonly backboneId: string;
  readonly repoId: string;
  readonly displayName: string;
  readonly attention: string;
  readonly positional: string;
  readonly ropeTheta: number;
  readonly license: string;
  readonly pinnedCommitSha: string;
}

export interface Tt209mCheckpointAudit {
  readonly id: string;
  readonly role: string;
  readonly displayName: string;
  readonly armId: Tt209mArmId | null;
  readonly towerABackboneId: string | null;
  readonly repoId: string;
  readonly filename: string;
  readonly pinnedCommitSha: string;
  readonly license: string;
  readonly safetensorsSha256: string;
  readonly safetensorsSha256Prefix: string;
  readonly headerSha256: string;
  readonly upstreamSourcePtSha256: string | null;
  readonly totalFileBytes: number;
  readonly headerPrefixBytes: number;
  readonly headerJsonBytes: number;
  readonly headerTotalBytes: number;
  readonly payloadBytes: number;
  readonly diffBytes: number;
  readonly integrityErrorCount: number;
  readonly sizeDualUnits: DualUnitBytes;
  readonly tensorCount: number;
  readonly exactParams: number;
  readonly nonBackboneKeys: readonly ({
    readonly dtype: string;
    readonly shape: readonly number[];
  } & (
    | { readonly key: string; readonly params: number; readonly bytes: number }
    | { readonly pattern: string; readonly count: number; readonly paramsEach: number;
        readonly totalParams: number; readonly totalBytes: number }
  ))[];
}

export interface Tt209mD4Params {
  readonly beta: FlatTensor2D;
  readonly tau: FlatTensor2D;
  readonly preTransformInverses: {
    readonly uBeta: string;
    readonly uTau: string;
  };
  readonly layerMeans: {
    readonly beta: readonly number[];
    readonly tau: readonly number[];
  };
  readonly globalSummary: Record<string, number>;
  readonly stageDCrossCheckMaxDiff: number;
}

export interface Tt209mDctSlotTelemetry {
  readonly numSlots: number;
  readonly wSlotModeNorms: readonly number[];
  readonly deltaSlotNorms: readonly number[];
  readonly eSlotNorms: readonly number[];
  readonly eSlotCosineMatrix: SymMatrixPacked;
  readonly singularValues: {
    readonly wSlot: readonly number[];
    readonly delta: readonly number[];
    readonly eSlot: readonly number[];
  };
  readonly effectiveRank: number;
  readonly stableRank: number;
  readonly deltaToPhiRatio: number;
  readonly eSlotFrob: number;
}

export interface Tt209mBridgeSvdOp {
  readonly quantiles: FlatTensor2D;
  readonly effectiveRank: readonly number[];
  readonly stableRank: readonly number[];
  readonly frobeniusNorm: readonly number[];
}

export interface Tt209mBridgeTelemetry {
  readonly tanhAlpha: FlatTensor2D;
  readonly tau: { readonly values: readonly number[] } & Partial<FlatTensor2D>;
  readonly gammaKRms: FlatTensor2D;
  readonly gammaVRms: FlatTensor2D;
  readonly wDil: FlatTensor3D;
  readonly wDilDiagMean: number;
  readonly wDilOffDiagMean: number;
  readonly svdSpectra: {
    readonly mode: string;
    readonly rank: number;
    readonly singularVectorsExcluded: boolean;
    readonly quantileLabels: readonly string[];
    readonly ops: Record<'a_k' | 'b_k' | 'a_v' | 'b_v', Tt209mBridgeSvdOp & { readonly top8: FlatTensor2D }> &
      Record<'m_k' | 'm_v', Tt209mBridgeSvdOp & { readonly top16: FlatTensor2D }>;
  };
  readonly globalSummary: Record<string, number>;
  readonly stageDCrossCheckMaxDiff: number;
}

export interface Tt209mDivergenceComparison {
  readonly referenceBackboneId: string;
  readonly embedSummary: Record<'wte' | 'ln_f', {
    readonly relL2: number;
    readonly cos: number;
    readonly normRatio: number;
  }>;
  readonly relativeL2Delta: FlatTensor2D;
  readonly cosineSimilarity: FlatTensor2D;
  readonly normRatio: FlatTensor2D;
  readonly submoduleMeans: Record<
    string,
    { readonly relL2: number; readonly cos: number; readonly normRatio: number }
  >;
}

export interface Tt209mArmLearnedParams {
  readonly d4?: Tt209mD4Params;
  readonly dctSlot?: Tt209mDctSlotTelemetry;
  readonly bridges?: Tt209mBridgeTelemetry;
  readonly crossTowerDivergence: {
    readonly vsTowerA: Tt209mDivergenceComparison;
    readonly vsTowerBInit?: Tt209mDivergenceComparison;
  };
}

export interface Tt209mPhase3Record {
  readonly arm: string;
  readonly logit_mode?: string;
  readonly dilution_mode?: string;
  readonly train_stage1: {
    readonly run_name: string;
    readonly last_step: number;
    readonly total_steps: number;
    readonly total_den_tokens: number;
    readonly trainable_params: number;
    readonly initial_loss: number;
    readonly final_loss: number;
    readonly avg_den_tok_per_s: number;
  };
  readonly d4_learned_stats?: Record<string, number> | null;
  readonly e1b_contiguous: {
    readonly nll_mean_4bin: number;
    readonly nll_t1_step1: number;
    readonly e2b_tower_b_f_attn_tok0?: number | null;
  };
  readonly e1b_spliced_4x256: {
    readonly nll_mean_4bin: number;
    readonly nll_t1_step1: number;
    readonly e2b_tower_b_f_attn_tok0?: number | null;
    readonly e2b_tower_b_f_attn_chunk_sum3?: number | null;
  };
  readonly e1c_directionality: {
    readonly nll_l2r: number;
    readonly nll_r2l: number;
    readonly delta_dir_r2l_minus_l2r: number;
  };
  readonly e2a_single_needle: Record<
    'contiguous' | 'spliced_4x240' | 'reordered_0to2',
    { readonly acc_4way: number; readonly margin_mean_nats: number }
  >;
  readonly e2a_multineedle: Record<
    'contiguous' | 'spliced_4x240' | 'reordered_0to2',
    { readonly acc_4way: number; readonly margin_mean_nats: number }
  >;
  readonly e3a_reversal: {
    readonly tower_b_acc: number;
    readonly tower_a_causal_acc: number;
    readonly tower_b_margin_nats: number;
    readonly bidir_gain_over_ar_pp: number;
  };
  readonly e3b_mini_crb: {
    readonly detection_auroc: number;
    readonly hit_at_1: number;
    readonly exact_repair_t1: number;
    readonly confidence_gap: number;
  };
  readonly cache_firewall?: {
    readonly firewall_sha1_invariant: boolean;
    readonly mbe_rollback_max_kv_err: number;
    readonly mbe_rollback_max_committed_err: number;
    readonly edlm_smoke_ess: number;
  };
}

export interface Tt209mDecoderMetric {
  readonly wall_s: number;
  readonly arm1_oracle_genppl: number;
  readonly olmo_cross_family_genppl: number;
  readonly distinct_2gram: number;
  readonly distinct_4gram: number;
  readonly chunk_256_entropy_bits: number;
  readonly chunk_256_entropy_min_bits: number;
  readonly s2d2_accept_rate?: number;
  readonly edlm_mean_ess?: number;
}

export interface Tt209mMbeStatEntry {
  readonly n_pairs: number;
  readonly nope_zero_right_slot: boolean;
  readonly fix_rate: number;
  readonly block_regression_rate: number;
  readonly net_repair_pp: number;
  readonly edited_frac: number;
  readonly max_rollback_committed_drift: number;
}

export interface Tt209mPhase25Record {
  readonly arm: string;
  readonly phase3_arm: string;
  readonly e3a_iterative_decoders: Record<
    string,
    { readonly n: number; readonly exact_acc: number }
  >;
  readonly e3c_mbe_boundary_repair: Record<string, Tt209mMbeStatEntry>;
  readonly decoders: Record<string, Tt209mDecoderMetric>;
}

export interface Tt209mTrainingCurve {
  readonly totalLoggedPoints: number;
  readonly steps: readonly number[];
  readonly denTokensM: readonly number[];
  readonly loss: readonly number[];
  readonly d4BetaMean?: readonly number[];
  readonly d4TauMean?: readonly number[];
  readonly meanAbsTanhAlpha?: readonly number[];
}

export interface Tt209mWsdMilestone {
  readonly milestone: string;
  readonly epistemicTag: string;
  readonly baseArmId: string;
  readonly continuationSteps: number;
  readonly steps: number;
  readonly tokensTrained: number;
  readonly trainLoss: number;
  readonly e1bContigNll: number;
  readonly e1bSplicedNll: number;
  readonly e1cDeltaDir: number;
  readonly e2aSingleSplicedAcc: number;
  readonly e2aSingleSplicedMargin: number;
  readonly e3aReversalAcc: number;
  readonly e3aBidirGainPp: number;
  readonly e3bAuroc: number;
  readonly e3bExactRepairT1: number;
  readonly e3aIterStaticAcc: number;
  readonly mbeTau050NetPp: number;
  readonly edlmK8OlmoGenPpl: number;
  readonly edlmK8MinEntropyBits: number;
  readonly s2d2RejectOlmoGenPpl: number;
}

export interface Tt209mFindingEntry {
  readonly id: string;
  readonly title: string;
  readonly group: string;
  readonly primaryTag: string;
  readonly evidenceAxes: {
    readonly origin: string;
    readonly verificationMethod: string;
    readonly scope: string;
    readonly resolutionStatus: string;
  };
  readonly isBrowserGuard: boolean;
  readonly summary: string;
  readonly sourceCitation: string;
}

export interface Tt209mSpecBundle {
  readonly schemaVersion: 'tt209m-glassweights-spec-v1';
  readonly epistemicTier: string;
  readonly executedInBrowser: boolean;
  readonly provenance: {
    readonly generatedAtUtc: string;
    readonly generatorScript: string;
    readonly gitCommit: string;
    readonly gitBranch: string;
    readonly armsIncluded: readonly Tt209mArmId[];
    readonly coreArmIds: readonly Tt209mCoreArmId[];
    readonly bonusArmIds: readonly Tt209mBonusArmId[];
    readonly fullBridgeSvd: boolean;
    readonly companionFiles: {
      readonly tracesFilename: string;
      readonly tracesSha256: string;
      readonly parityFixtureFilename: string;
      readonly parityFixtureSha256: string;
    };
  };
  readonly zeroWeightRedistributionProof: {
    readonly rawCheckpointWeightsIncluded: boolean;
    readonly backboneMatricesIncluded: boolean;
    readonly embeddingsOrLmHeadIncluded: boolean;
    readonly tokenizerFilesIncluded: boolean;
    readonly reconstructibleCheckpoint: boolean;
    readonly singularVectorsExcluded: boolean;
    readonly totalUniqueCheckpointParams: number;
    readonly exportedScalarTelemetryCount: number;
    readonly exportedParamRatio: number;
    readonly exportedParamRatioPct: number;
    readonly maxNumericArrayLength: number;
    readonly statement: string;
  };
  readonly architectureSpec: {
    readonly epistemicTier: string;
    readonly epistemicTag: string;
    readonly backboneTemplate: Record<string, unknown>;
    readonly royerBackbones: Record<string, Tt209mRoyerBackbone>;
    readonly arms: Record<Tt209mArmId, Tt209mArmSpec>;
  };
  readonly checkpoints: {
    readonly epistemicTier: string;
    readonly epistemicTag: string;
    readonly allZeroByteDiff: boolean;
    readonly totalIntegrityErrors: number;
    readonly towerABackbones: readonly Tt209mCheckpointAudit[];
    readonly towerBArms: readonly Tt209mCheckpointAudit[];
  };
  readonly learnedParameters: {
    readonly epistemicTier: string;
    readonly epistemicTag: string;
    readonly bf16QuantizationFloorRelL2: number;
    readonly layerSubmodules: readonly string[];
    readonly byArm: Record<Tt209mArmId, Tt209mArmLearnedParams>;
  };
  readonly stageDScoreboard: {
    readonly epistemicTier: string;
    readonly epistemicTag: string;
    readonly arms: Record<
      Tt209mArmId,
      { readonly phase3: Tt209mPhase3Record; readonly phase25: Tt209mPhase25Record }
    >;
    readonly trainingCurves: Record<string, Tt209mTrainingCurve>;
    readonly scalingScoutSummary: readonly Tt209mWsdMilestone[];
    readonly scalingScoutNote: string;
  };
  readonly findingsLedger: {
    readonly epistemicTier: string;
    readonly count: number;
    readonly entries: readonly Tt209mFindingEntry[];
  };
}

export interface Tt209mTokenPred {
  readonly tokenId: number;
  readonly text: string;
  readonly prob: number;
}

export interface Tt209mNiahPrediction extends Tt209mTokenPred { readonly logit: number }
export interface Tt209mE3aPrediction extends Tt209mTokenPred { readonly logProb: number }

export interface Tt209mNiahArmCondition {
  readonly armId: Tt209mArmId;
  readonly correct: boolean;
  readonly targetSlot0Prob: number;
  readonly candidateLogProbs: readonly number[];
  readonly logitMarginNats: number;
  readonly top5Predictions: readonly Tt209mNiahPrediction[];
  readonly sinkMassPos0: FlatTensor2D;
  readonly chunkStartMass: FlatTensor2D;
  readonly needleAttnMass: FlatTensor2D;
  readonly towerASinkPos0Summary: FlatTensorSummary;
  readonly keyLandmarkAttnSlices: {
    readonly layerIndices: readonly number[];
    readonly binLabels: readonly string[];
    readonly attnMass: FlatTensor3D;
    readonly prefix32BinsHeadMean: FlatTensor2D;
  };
  readonly cBlkProfile?: {
    readonly layerIndices: readonly number[];
    readonly nBins: number;
    readonly cBlk: FlatTensor2D;
  };
  readonly d4BiasProfile?: {
    readonly layerIndices: readonly number[];
    readonly nBins: number;
    readonly bias: FlatTensor2D;
  };
  readonly caseBBridgeProfile?: {
    readonly crossNormRatio: FlatTensor2D;
    readonly crossNeedleMass: FlatTensor2D;
    readonly crossChunkStartMass: FlatTensor2D;
  };
}

export interface Tt209mE1bCompanionArm {
  readonly armId: Tt209mArmId;
  readonly towerBSinkPos0_contiguous: FlatTensor2D;
  readonly towerBSinkPos0_spliced_4x256: FlatTensor2D;
  readonly towerBChunkStartSum_spliced_4x256: FlatTensor2D;
  readonly cBlkPos0ByBlock_contiguous?: {
    readonly layerIndices: readonly number[];
    readonly blockIndices: readonly number[];
    readonly values: FlatTensor2D;
  };
  readonly cBlkPos0ByBlock_spliced_4x256?: {
    readonly layerIndices: readonly number[];
    readonly blockIndices: readonly number[];
    readonly values: FlatTensor2D;
  };
}

export interface Tt209mE3aStep {
  readonly stepIndex: number;
  readonly nfeCount: number;
  readonly nMaskedBefore: number;
  readonly nMaskedAfter: number;
  readonly unmaskedSlots: readonly number[];
  readonly acceptedCount: number;
  readonly rejectedCount: number;
  readonly meanEntropy: number;
  readonly minEntropy: number;
  readonly slotTokenIds: readonly number[];
  readonly slotEntropy: readonly number[];
  readonly slotTop1Prob: readonly number[];
  readonly pickedTop3TokenIds: readonly number[];
  readonly pickedTop3Probs: readonly number[];
}

export interface Tt209mE3aArm {
  readonly armId: Tt209mArmId;
  readonly itemIndex: number;
  readonly towerACausalMarginNats: number;
  readonly towerACausalCorrect: boolean;
  readonly towerBMarginNats: number;
  readonly towerBCorrect: boolean;
  readonly towerBCandidateProbs: readonly number[];
  readonly inBlockSuffixAttn: readonly number[]; // 16 positions, plus anchor for Option 2C
  readonly top5Predictions: readonly Tt209mE3aPrediction[];
  readonly iterativeUnmasking?: {
    readonly numSteps: number;
    readonly temperature: number;
    readonly seed: number;
    readonly finalTokenIds: readonly number[];
    readonly exactMatchSlot0: boolean;
    readonly steps: readonly Tt209mE3aStep[];
    readonly tokenTextVocab: Record<string, string>;
  };
}

export interface Tt209mE3bArm {
  readonly armId: Tt209mArmId;
  readonly corruptSlotIndex: number;
  readonly originalTokenId: number;
  readonly originalTokenText: string;
  readonly corruptedTokenId: number;
  readonly corruptedTokenText: string;
  readonly pass1SlotConf: readonly number[];
  readonly pass1SlotEntropy: readonly number[];
  readonly localizedSlot: number;
  readonly hitAt1: boolean;
  readonly repairedTokenId: number;
  readonly repairedTokenText: string;
  readonly exactRepair: boolean;
  readonly pass2Top5: readonly Tt209mTokenPred[];
}

export interface Tt209mMbeArmTrace {
  readonly armId: Tt209mArmId;
  readonly slotPolicy: string;
  readonly nopeZeroRightSlot: boolean;
  readonly corruptedTokenId: number;
  readonly corruptedTokenText: string;
  readonly k1Accuracy: number;
  readonly k2Accuracy: number;
  readonly boundaryDeltaPp: number;
  readonly repairedCorruptSlot: boolean;
  readonly cleanSlotRegressions: readonly number[];
  readonly prevBlockDeltaCMax: number;
  readonly maxRollbackCommittedErr: number;
  readonly maxRollbackKvErr: number;
  readonly naiveTruncationCommittedErr: number;
  readonly cacheSha1BeforeRollback: string;
  readonly cacheSha1AfterRollback: string;
  readonly cacheRollbackExact: boolean;
  readonly k1PredTokenIds: readonly number[];
  readonly k2PredTokenIds: readonly number[];
  readonly k2SlotEntropy: readonly number[];
  readonly k2SlotConfidence: readonly number[];
  readonly slotCollisionCosine: readonly number[] | null;
  readonly iterations: readonly {
    readonly iterIndex: number;
    readonly remaskSlots: readonly number[];
    readonly changedSlots: readonly number[];
  }[];
  readonly tokenTextVocab: Record<string, string>;
}

export interface Tt209mSamplerRun {
  readonly samplerLabel: string;
  readonly totalNfe: number;
  readonly totalBlocks: number;
  readonly distinct2gram: number;
  readonly distinct4gram: number;
  readonly chunk256EntropyBits: number;
  readonly minTokenEntropyH: number;
  readonly repetitionDetected: boolean;
  readonly generatedText: string;
  readonly generatedTokenIds: readonly number[];
  readonly blockSummaries: readonly {
    readonly blockIndex: number;
    readonly nfeCount: number;
    readonly acceptedCount: number;
    readonly rejectedCount: number;
    readonly ess: number | null;
    readonly meanEntropy: number;
    readonly minEntropy: number;
  }[];
  readonly events: readonly {
    readonly blockIndex: number;
    readonly stepIndex: number;
    readonly nfeCount: number;
    readonly acceptedCount: number;
    readonly rejectedCount: number;
    readonly ess: number | null;
    readonly meanEntropy: number;
    readonly minEntropy: number;
    readonly unmaskedSlots: readonly number[];
    readonly rejectedSlots: readonly number[];
  }[];
  readonly acceptRate?: number;
  readonly meanEss?: number;
  readonly block0Drafts?: readonly {
    readonly draftIndex: number;
    readonly selected: boolean;
    readonly logPb: number;
    readonly logPa: number;
    readonly importanceWeight: number;
    readonly tokenIds: readonly number[];
  }[];
}

export interface Tt209mTracesBundle {
  readonly schemaVersion: 'tt209m-glassweights-traces-v1';
  readonly epistemicTier: string;
  readonly epistemicTag: string;
  readonly trajectorySource: string;
  readonly badge: string;
  readonly executedInBrowser: boolean;
  readonly parityFixtureSha256: string;
  readonly checkpointSha256ByArm: Record<Tt209mArmId, string>;
  readonly gate0ParityProof: {
    readonly verifiedMaxAbsLogitDiff: number;
    readonly verifiedMaxAbsKvDiff: number;
    readonly verifiedMaxRepeatDiff: number;
    readonly cacheImmutabilitySha1Verified: boolean;
    readonly allArmsPassed: boolean;
    readonly armsVerified: readonly Tt209mArmId[];
    readonly byArm: Record<
      Tt209mArmId,
      {
        readonly arm_id: Tt209mArmId;
        readonly max_hidden_diff: number;
        readonly static_tok_match: boolean;
        readonly s2d2_tok_match: boolean;
        readonly edlm_tok_match: boolean;
        readonly mbe_tok_match: boolean;
        readonly max_kv_diff: number;
        readonly max_logit_diff: number;
        readonly repeat_diff: number;
        readonly max_row_sum_err: number;
        readonly max_y_shadow_diff: number;
        readonly max_y_shadow_sum_diff: number;
        readonly firewall_sha1_invariant: boolean;
        readonly mbe_rollback_max_kv_err: number;
        readonly mbe_rollback_max_committed_err: number;
        readonly edlm_ess_diff: number;
        readonly passed: boolean;
      }
    >;
  };
  readonly niahTrace: {
    readonly promptId: string;
    readonly chunkLength: number;
    readonly nChunks: number;
    readonly prefixLength: number;
    readonly totalTokens: number;
    readonly chunkBoundaries: readonly number[];
    readonly needleText: string;
    readonly candidateTokenIds: readonly (readonly [number, number])[];
    readonly candidateTexts: readonly string[];
    readonly conditions: Record<
      Tt209mNiahCondition,
      {
        readonly needleSpan: readonly [number, number];
        readonly querySpan: readonly [number, number];
        readonly byArm: Record<Tt209mArmId, Tt209mNiahArmCondition>;
      }
    >;
    readonly e1b4x256Companion: {
      readonly seqIndex: number;
      readonly seqLen: number;
      readonly blockSize: number;
      readonly maskBin: number;
      readonly chunkBoundaries: readonly number[];
      readonly byArm: Record<Tt209mArmId, Tt209mE1bCompanionArm>;
    };
  };
  readonly diffusionRepairTrace: {
    readonly blockSize: number;
    readonly e3a: {
      readonly taskKind: string;
      readonly iterativeItemIndex: number;
      readonly items: readonly {
        readonly itemIndex: number;
        readonly category: string;
        readonly promptTailTokenIds: readonly number[];
        readonly promptTailTokenTexts: readonly string[];
        readonly goldBlockTokenIds: readonly number[];
        readonly goldBlockTokenTexts: readonly string[];
        readonly candidateTokenIds: readonly number[];
        readonly candidateTexts: readonly string[];
        readonly byArm: Record<Tt209mArmId, Tt209mE3aArm>;
      }[];
    };
    readonly e3b: {
      readonly taskKind: string;
      readonly docIndex: number;
      readonly promptTailTokenIds: readonly number[];
      readonly promptTailTokenTexts: readonly string[];
      readonly cleanBlockTokenIds: readonly number[];
      readonly cleanBlockTokenTexts: readonly string[];
      readonly corruptSlotIndex: number;
      readonly byArm: Record<Tt209mArmId, Tt209mE3bArm>;
    };
  };
  readonly mbeBoundaryTrace: {
    readonly taskLabel: string;
    readonly blockSizeB: number;
    readonly windowSize2B: number;
    readonly boundarySlotIndex: number;
    readonly corruptSlotIndex: number;
    readonly promptTailTokenIds: readonly number[];
    readonly promptTailTokenTexts: readonly string[];
    readonly goldWindowTokenIds: readonly number[];
    readonly goldWindowTokenTexts: readonly string[];
    readonly byArm: Record<Tt209mArmId, Tt209mMbeArmTrace>;
    readonly alternateSlotPolicyByArm: Record<string, Tt209mMbeArmTrace>;
  };
  readonly samplerTrace: {
    readonly primaryArmId: Tt209mArmId;
    readonly promptTokenIds: readonly number[];
    readonly promptTokenTexts: readonly string[];
    readonly nBlocks: number;
    readonly blockSize: number;
    readonly temperature: number;
    readonly seed: number;
    readonly byArm: Record<
      Tt209mArmId,
      {
        readonly armId: Tt209mArmId;
        readonly samplers: Record<Tt209mSamplerKind, Tt209mSamplerRun>;
        readonly tokenTextVocab: Record<string, string>;
      }
    >;
  };
}

// ---------------------------------------------------------------------------
// Formatting & UI-String Hygiene Guards
// ---------------------------------------------------------------------------

/**
 * Formats near-zero MBE rollback committed errors (`3.814697e-6` / `7.629395e-6`)
 * with `>= 6` significant figures so they never silently round to `0.0000` (`TT17`).
 */
export function formatRollbackDrift(value: number): string {
  if (!Number.isFinite(value)) {
    return '0.0';
  }
  if (value === 0) {
    return '0.0';
  }
  const abs = Math.abs(value);
  if (abs < 1e-3) {
    return value.toExponential(6).replace(/e\+?(-?\d+)$/, 'e$1');
  }
  if (abs < 1) {
    return value.toFixed(5);
  }
  return value.toFixed(3);
}

/**
 * Formats a finite scalar with `decimals` decimal places, normalizing `-0` to `0`.
 */
export function formatSafeFixed(value: number, decimals = 4): string {
  if (!Number.isFinite(value)) {
    return '0.0';
  }
  const normalized = Math.abs(value) < Math.pow(10, -(decimals + 2)) ? 0 : value;
  const fixed = normalized.toFixed(decimals);
  return fixed === `-0.${'0'.repeat(decimals)}` ? `0.${'0'.repeat(decimals)}` : fixed;
}

/**
 * Playwright `assertCleanUiStrings()` parity guard: detects `Infinity`, `∞`, `NaN`, or `undefined`.
 */
export function findForbiddenTt209mString(text: string): string | null {
  if (/Infinity/i.test(text)) return 'Infinity';
  if (text.includes('\u221e')) return 'infinity-symbol';
  if (/\bNaN\b/.test(text)) return 'NaN';
  if (/\bundefined\b/.test(text)) return 'undefined';
  return null;
}

export function sanitizeUiText(text: string): string {
  return text
    .replace(/Infinity/gi, 'MAX')
    .replace(/\u221e/g, 'MAX')
    .replace(/\bNaN\b/g, '0')
    .replace(/\bundefined\b/g, 'none');
}

export function escapeHtml(text: string): string {
  return sanitizeUiText(text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
