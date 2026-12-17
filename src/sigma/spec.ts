/**
 * Canonical Architecture Specifications, 14-Checkpoint HF Inventory, Dual-Scale Disclosure,
 * Precision Stratigraphy & Miniature Vocabulary for NVIDIA Nemotron-Labs-Sigma (3B / 8B)
 * (`src/sigma/spec.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§1, §3, §4, §5, §6, §7, §8, §10, §14).
 * 100% clean-room original TypeScript — zero DOM, WebGL, Node built-ins, ambient RNG, or sibling imports.
 */

import type {
  SigmaA17RowContract,
  SigmaCheckpointEntry,
  SigmaDualScaleRatioRow,
  SigmaEqualNumberEntry,
  SigmaExecutionCoord,
  SigmaExecutionPolicy,
  SigmaLayerNLOperatorRow,
  SigmaMiniConfig,
  SigmaModelScale,
  SigmaPrecisionStratigraphyRow,
  SigmaProductionConfig,
  SigmaSchedulePreset,
  SigmaSchedulePresetId,
} from './types';

// ============================================================================
// LOCKED SPECIAL TOKEN IDS, SEEDS & SESSION BUDGET CONSTANTS
// ============================================================================

export const SIGMA_PAD_TOKEN_ID = 0 as const;
export const SIGMA_BOS_TOKEN_ID = 1 as const;
export const SIGMA_EOS_TOKEN_ID = 2 as const;
export const SIGMA_IM_START_TOKEN_ID = 10 as const;
export const SIGMA_IM_END_TOKEN_ID = 11 as const;
export const SIGMA_THINK_TOKEN_ID = 12 as const;
export const SIGMA_END_THINK_TOKEN_ID = 13 as const;
export const SIGMA_TOOL_CALL_TOKEN_ID = 14 as const;
export const SIGMA_END_TOOL_CALL_TOKEN_ID = 15 as const;
export const SIGMA_TOOL_RESPONSE_TOKEN_ID = 16 as const;
export const SIGMA_END_TOOL_RESPONSE_TOKEN_ID = 17 as const;

/** Deterministic default seeds for co-resident C1 (`3b`) and C2 (`8b`) miniature weights. */
export const SIGMA_SEED_C1 = 0x5164a3b1 as const;
export const SIGMA_SEED_C2 = 0x5164a8b2 as const;

/** Canonical binary framing header for SHA-256 weight digest parity with PyTorch 2.15.0. */
export const SIGMA_WEIGHT_DIGEST_MAGIC = 'SIGMA-MINI-V1\n' as const;

/** Locked browser runtime caps (`SIGMA0_ARCHITECTURE_AUDIT.md` §10.4, §11.2). */
export const SIGMA_SESSION_RAM_CAP_BYTES = 12_582_912 as const; // 12.00 MiB
export const SIGMA_ATLAS_BUDGET_BYTES = 524_288 as const;       // 512.00 KiB (`384 KiB` allocated)
export const SIGMA_MAX_COW_BRANCHES = 3 as const;
export const SIGMA_KV_RAIL_MAX_ENTRIES = 24 as const;
export const SIGMA_STEERING_CLIP_RADIUS = 2.5 as const;

// ============================================================================
// SAFE FP64 SCHEDULE ENDPOINT HELPER (DIRECT SIGMOID — NEVER `sqrt(1 - alpha^2)`)
// ============================================================================

function sigmoidF64(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

function buildSchedulePreset(params: {
  readonly id: SigmaSchedulePresetId;
  readonly label: string;
  readonly gammaMin: number;
  readonly gammaMax: number;
  readonly provenance: string;
  readonly tag: SigmaSchedulePreset['tag'];
  readonly isBugFallback: boolean;
}): SigmaSchedulePreset {
  const { id, label, gammaMin, gammaMax, provenance, tag, isBugFallback } = params;
  return Object.freeze({
    id,
    label,
    gammaMin,
    gammaMax,
    gammaBounds: Object.freeze([gammaMin, gammaMax] as const),
    sigma0: Math.sqrt(sigmoidF64(gammaMin)),
    alpha0: Math.sqrt(sigmoidF64(-gammaMin)),
    sigma1: Math.sqrt(sigmoidF64(gammaMax)),
    alpha1: Math.sqrt(sigmoidF64(-gammaMax)),
    provenance,
    tag,
    isBugFallback,
  });
}

// ============================================================================
// VERIFIED LEARNED SCHEDULE ENDPOINT PRESETS (`C-4`, AUDIT §1.4 & §14.2)
// ============================================================================

export const SIGMA_SCHEDULE_PRESETS: Readonly<Record<SigmaSchedulePresetId, SigmaSchedulePreset>> =
  Object.freeze({
    ms_susreg_3b: buildSchedulePreset({
      id: 'ms_susreg_3b',
      label: 'MS-SUSReg 3B (HF provenance.json)',
      gammaMin: -5.4150390625,
      gammaMax: 4.8548903465271,
      provenance:
        'Exact trained FP64 endpoints from official HF 3B provenance.json (sigma_0 = 0.0666).',
      tag: 'VERIFIED-CANONICAL',
      isBugFallback: false,
    }),
    ms_susreg_8b: buildSchedulePreset({
      id: 'ms_susreg_8b',
      label: 'MS-SUSReg 8B (HF provenance.json)',
      gammaMin: -5.056530952453613,
      gammaMax: 4.907005786895752,
      provenance:
        'Exact trained FP64 endpoints from official HF 8B provenance.json (sigma_0 = 0.0795).',
      tag: 'VERIFIED-CANONICAL',
      isBugFallback: false,
    }),
    sigma_unreg_3b: buildSchedulePreset({
      id: 'sigma_unreg_3b',
      label: 'Sigma-unreg 3B (arxiv.tex gamma_vs_t.pdf)',
      gammaMin: -8.188,
      gammaMax: 5.0,
      provenance:
        'Unregularized 3B schedule endpoints from arxiv.tex figures/gamma_vs_t.pdf (sigma_0 = 0.0167; DDIM-32 eta = 0.1862).',
      tag: 'VERIFIED-CANONICAL',
      isBugFallback: false,
    }),
    hf_bug_a_fallback: buildSchedulePreset({
      id: 'hf_bug_a_fallback',
      label: 'HF Bug-A Legacy Fallback [-3.0, 6.0]',
      gammaMin: -3.0,
      gammaMax: 6.0,
      provenance:
        'Hardcoded fallback triggered on all 4 HF base/instruct repos when config.json omits schedule_parameterization (S17, sigma_0 = 0.2178).',
      tag: 'IMPL-SPECIFIC',
      isBugFallback: true,
    }),
  });

// ============================================================================
// PRODUCTION 3B / 8B CONFIGS (`C1` / `C2`, AUDIT §3.1, §3.3, §6.3, §10.3)
// ============================================================================

const PROD_3B_CBB = 26 * (4 * 3072 * 4096 + 4 * 3072 * 1024 + 6 * 3072 * 9216); // 6,052,380,672
const PROD_8B_CBB = 34 * (4 * 4096 * 4096 + 4 * 4096 * 1024 + 6 * 4096 * 14336); // 14,831,058,944
const PROD_3B_TCROSS_FULL = (PROD_3B_CBB + 2 * 3072 * 131072) / (4 * 26 * 4096); // 16,098.461538461539
const PROD_8B_TCROSS_FULL = (PROD_8B_CBB + 2 * 4096 * 131072) / (4 * 34 * 4096); // 28,551.529411764706

export const SIGMA_PROD_CONFIGS: Readonly<Record<SigmaModelScale, SigmaProductionConfig>> =
  Object.freeze({
    '3b': Object.freeze({
      scale: '3b',
      configId: 'C1',
      modelName: 'NVIDIA-Nemotron-Labs-Sigma-3B',
      modelType: 'nemotron_labs_sigma',
      architectureName: 'NemotronLabsSigmaModel',
      backboneFamily: 'Ministral-3 style (Pre-RMSNorm, GQA 32Q/8KV, SwiGLU, DeepSeek-V3 YaRN, Llama-4 Q-temp, 0 AdaLN)',
      numHiddenLayers: 26,
      hiddenSize: 3072,
      intermediateSize: 9216,
      numAttentionHeads: 32,
      numKeyValueHeads: 8,
      kvGroupSize: 4,
      headDim: 128,
      qProjOutDim: 4096,
      kvProjOutDim: 1024,
      vocabSize: 131072,
      latentDim: 16,
      sinusoidalDim: 64,
      sinusoidalFreqCount: 32,
      blockSize: 32,
      bernsteinDegree: 32,
      drafterLoraRank: 128,
      rmsNormEps: 1e-5,
      embeddingNormEps: 1e-8,
      ropeTheta: 1_000_000,
      originalMaxPositionEmbeddings: 16384,
      baseMaxPositionEmbeddings: 4096,
      instructMaxPositionEmbeddings: 8192,
      yarnNominalFactor: 16.0,
      yarnEffectiveFactorBase: 0.25,
      yarnEffectiveFactorInstruct: 0.5,
      yarnBetaFast: 32.0,
      yarnBetaSlow: 1.0,
      yarnMscale: 1.0,
      yarnMscaleAllDim: 1.0,
      llama4ScalingBeta: 0.1,
      tieWordEmbeddings: false,
      bias: false,
      adaLnLayers: 0,
      defaultDisableOutputPrior: false,
      bosTokenId: 1,
      eosTokenIdBase: 2,
      eosTokenIdInstruct: 11,
      padTokenId: 0,
      modeDKDiff: 128,
      modeDKRec: 8,
      backboneParams: 3_026_353_152,
      singleVocabMatrixParams: 402_653_184,
      auxF32Params: 2_097_186,
      auxBf16Params: 294_912,
      auxTotalParams: 2_392_098,
      totalParams2VD: 3_834_051_618,
      totalParams3VD: 4_236_704_802,
      headlineParams2VDExclAux: 3_831_659_520,
      structuralParams3VDExclAux: 4_234_312_704,
      drafterLoraParams: 37_486_592,
      drafterHeadParams: 402_653_184,
      drafterTotalParams: 440_139_776,
      kvToLatentElementRatio: 3328,
      backboneFlopCoeffCbb: PROD_3B_CBB,
      tCrossBackboneOnly: 14208,
      tCrossFullDenseHead: PROD_3B_TCROSS_FULL,
      tCrossPackedM3: 2 * PROD_3B_TCROSS_FULL,
      layerNlDeadDenseFraction: 35 / 37,
      defaultSchedulePresetId: 'ms_susreg_3b',
      defaultGammaBounds: SIGMA_SCHEDULE_PRESETS.ms_susreg_3b.gammaBounds,
      weightLicense: 'nvidia-nemotron-open-model-license',
    }),
    '8b': Object.freeze({
      scale: '8b',
      configId: 'C2',
      modelName: 'NVIDIA-Nemotron-Labs-Sigma-8B',
      modelType: 'nemotron_labs_sigma',
      architectureName: 'NemotronLabsSigmaModel',
      backboneFamily: 'Ministral-3 style (Pre-RMSNorm, GQA 32Q/8KV, SwiGLU, DeepSeek-V3 YaRN, Llama-4 Q-temp, 0 AdaLN)',
      numHiddenLayers: 34,
      hiddenSize: 4096,
      intermediateSize: 14336,
      numAttentionHeads: 32,
      numKeyValueHeads: 8,
      kvGroupSize: 4,
      headDim: 128,
      qProjOutDim: 4096,
      kvProjOutDim: 1024,
      vocabSize: 131072,
      latentDim: 16,
      sinusoidalDim: 64,
      sinusoidalFreqCount: 32,
      blockSize: 32,
      bernsteinDegree: 32,
      drafterLoraRank: 128,
      rmsNormEps: 1e-5,
      embeddingNormEps: 1e-8,
      ropeTheta: 1_000_000,
      originalMaxPositionEmbeddings: 16384,
      baseMaxPositionEmbeddings: 4096,
      instructMaxPositionEmbeddings: 8192,
      yarnNominalFactor: 16.0,
      yarnEffectiveFactorBase: 0.25,
      yarnEffectiveFactorInstruct: 0.5,
      yarnBetaFast: 32.0,
      yarnBetaSlow: 1.0,
      yarnMscale: 1.0,
      yarnMscaleAllDim: 1.0,
      llama4ScalingBeta: 0.1,
      tieWordEmbeddings: false,
      bias: false,
      adaLnLayers: 0,
      defaultDisableOutputPrior: false,
      bosTokenId: 1,
      eosTokenIdBase: 2,
      eosTokenIdInstruct: 11,
      padTokenId: 0,
      modeDKDiff: 128,
      modeDKRec: 8,
      backboneParams: 7_415_812_096,
      singleVocabMatrixParams: 536_870_912,
      auxF32Params: 2_097_186,
      auxBf16Params: 393_216,
      auxTotalParams: 2_490_402,
      totalParams2VD: 8_492_044_322,
      totalParams3VD: 9_028_915_234,
      headlineParams2VDExclAux: 8_489_553_920,
      structuralParams3VDExclAux: 9_026_424_832,
      drafterLoraParams: 57_933_824,
      drafterHeadParams: 536_870_912,
      drafterTotalParams: 594_804_736,
      kvToLatentElementRatio: 4352,
      backboneFlopCoeffCbb: PROD_8B_CBB,
      tCrossBackboneOnly: 26624,
      tCrossFullDenseHead: PROD_8B_TCROSS_FULL,
      tCrossPackedM3: 2 * PROD_8B_TCROSS_FULL,
      layerNlDeadDenseFraction: 25 / 26,
      defaultSchedulePresetId: 'ms_susreg_8b',
      defaultGammaBounds: SIGMA_SCHEDULE_PRESETS.ms_susreg_8b.gammaBounds,
      weightLicense: 'nvidia-nemotron-open-model-license',
    }),
  });

// ============================================================================
// LOCKED `FullDepth-Narrow` MINIATURE CONFIGS (`C-1`, AUDIT §10.1)
// ============================================================================

export const SIGMA_MINI_CONFIGS: Readonly<Record<SigmaModelScale, SigmaMiniConfig>> =
  Object.freeze({
    '3b': Object.freeze({
      scale: '3b',
      configId: 'C1',
      profileName: 'FullDepth-Narrow',
      numHiddenLayers: 26,
      hiddenSize: 24,
      intermediateSize: 72,
      numAttentionHeads: 8,
      numKeyValueHeads: 2,
      kvGroupSize: 4,
      headDim: 4,
      rotaryPlanes: 2,
      qProjOutDim: 32,
      kvProjOutDim: 8,
      vocabSize: 256,
      latentDim: 16,
      sinusoidalDim: 64,
      sinusoidalFreqCount: 32,
      blockSize: 8,
      drafterLoraRank: 2,
      bernsteinDegree: 32,
      legacyMlpHiddenDim: 1024,
      maxVizContextLen: 128,
      maxHeadroomContextLen: 256,
      cooperativeChunkLayers: 4,
      cooperativeSliceBudgetMs: 8,
      rmsNormEps: 1e-5,
      embeddingNormEps: 1e-8,
      ropeTheta: 1_000_000,
      originalMaxPositionEmbeddings: 16384,
      maxPositionEmbeddings: 4096,
      yarnNominalFactor: 16.0,
      yarnEffectiveFactor: 0.25,
      yarnBetaFast: 32.0,
      yarnBetaSlow: 1.0,
      yarnMscale: 1.0,
      yarnMscaleAllDim: 1.0,
      llama4ScalingBeta: 0.1,
      tieWordEmbeddings: false,
      bias: false,
      adaLnLayers: 0,
      vocabTileSize: 64,
      modeDKDiff: 128,
      modeDKRec: 8,
      defaultModeDCandidateLen: 8,
      supportedModeDCandidateLens: Object.freeze([8, 16, 32] as const),
      bosTokenId: SIGMA_BOS_TOKEN_ID,
      eosTokenId: SIGMA_EOS_TOKEN_ID,
      padTokenId: SIGMA_PAD_TOKEN_ID,
      imStartTokenId: SIGMA_IM_START_TOKEN_ID,
      imEndTokenId: SIGMA_IM_END_TOKEN_ID,
      defaultSeed: SIGMA_SEED_C1,
      defaultSchedulePresetId: 'ms_susreg_3b',
      defaultGammaBounds: SIGMA_SCHEDULE_PRESETS.ms_susreg_3b.gammaBounds,
    }),
    '8b': Object.freeze({
      scale: '8b',
      configId: 'C2',
      profileName: 'FullDepth-Narrow',
      numHiddenLayers: 34,
      hiddenSize: 32,
      intermediateSize: 112,
      numAttentionHeads: 8,
      numKeyValueHeads: 2,
      kvGroupSize: 4,
      headDim: 4,
      rotaryPlanes: 2,
      qProjOutDim: 32,
      kvProjOutDim: 8,
      vocabSize: 256,
      latentDim: 16,
      sinusoidalDim: 64,
      sinusoidalFreqCount: 32,
      blockSize: 8,
      drafterLoraRank: 2,
      bernsteinDegree: 32,
      legacyMlpHiddenDim: 1024,
      maxVizContextLen: 128,
      maxHeadroomContextLen: 256,
      cooperativeChunkLayers: 4,
      cooperativeSliceBudgetMs: 8,
      rmsNormEps: 1e-5,
      embeddingNormEps: 1e-8,
      ropeTheta: 1_000_000,
      originalMaxPositionEmbeddings: 16384,
      maxPositionEmbeddings: 4096,
      yarnNominalFactor: 16.0,
      yarnEffectiveFactor: 0.25,
      yarnBetaFast: 32.0,
      yarnBetaSlow: 1.0,
      yarnMscale: 1.0,
      yarnMscaleAllDim: 1.0,
      llama4ScalingBeta: 0.1,
      tieWordEmbeddings: false,
      bias: false,
      adaLnLayers: 0,
      vocabTileSize: 64,
      modeDKDiff: 128,
      modeDKRec: 8,
      defaultModeDCandidateLen: 8,
      supportedModeDCandidateLens: Object.freeze([8, 16, 32] as const),
      bosTokenId: SIGMA_BOS_TOKEN_ID,
      eosTokenId: SIGMA_EOS_TOKEN_ID,
      padTokenId: SIGMA_PAD_TOKEN_ID,
      imStartTokenId: SIGMA_IM_START_TOKEN_ID,
      imEndTokenId: SIGMA_IM_END_TOKEN_ID,
      defaultSeed: SIGMA_SEED_C2,
      defaultSchedulePresetId: 'ms_susreg_8b',
      defaultGammaBounds: SIGMA_SCHEDULE_PRESETS.ms_susreg_8b.gammaBounds,
    }),
  });

// ============================================================================
// DEFAULT EXECUTION POLICIES: PAPER-OPTIMAL (`C-2`) VS. HF-SHIPPED
// ============================================================================

export const SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL: SigmaExecutionPolicy = Object.freeze({
  hfRevision: null,
  usePackedM3: true,
  useFusedM4: true,
  pruneLayerNL: true,
  terminalMapBypass: true,
  modeCSchedule: 'III-A',
  modeCDrafter: 'paper_lora',
  dmdVariant: 'paper_alg3_M',
  disableOutputPrior: false,
  dmdSelfCondFlag: 1,
});

export const SIGMA_POLICY_HF_SHIPPED: SigmaExecutionPolicy = Object.freeze({
  hfRevision: 'november',
  usePackedM3: false,
  useFusedM4: false,
  pruneLayerNL: false,
  terminalMapBypass: false,
  modeCSchedule: 'hf_eager',
  modeCDrafter: 'hf_zero_lora',
  dmdVariant: 'hf_generate_M_plus_1',
  disableOutputPrior: false,
  dmdSelfCondFlag: 1,
});

// ============================================================================
// OFFICIAL 14-CHECKPOINT HF COLLECTION INVENTORY (`nvidia/nemotron-labs-sigma`, §2.2 & §3.3)
// ============================================================================

export const SIGMA_CHECKPOINT_INVENTORY: readonly SigmaCheckpointEntry[] = Object.freeze([
  Object.freeze({
    index: 1,
    repoId: 'nvidia/Nemotron-Labs-Sigma-3B',
    shortName: 'Sigma-3B',
    pinnedCommitSha: '7eff02e0b72dace46d9084430330c192bf5a4386',
    scale: '3b',
    structuralClass: '3B-2VD',
    shards: 2,
    tensorCount: 243,
    exactParams: 3_834_051_618,
    payloadBytes: 7_672_297_608,
    totalFileBytes: 7_672_326_160,
    maxPositionEmbeddings: 4096,
    configScheduleParam: null,
    onDiskHasBernsteinTensors: true,
    includeArHead: false,
    nativeFamily: null,
    nativeNfe: null,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugA', 'BugC', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 1 (3B-2VD): strips ar_head; config.json omits schedule_parameterization (Bug A drops trained Bernstein endpoints to [-3.0, 6.0]).',
  }),
  Object.freeze({
    index: 2,
    repoId: 'nvidia/Nemotron-Labs-Sigma-3B-instruct',
    shortName: 'Sigma-3B-instruct',
    pinnedCommitSha: '057a0843f4979c1f8ef0182b194dd1133e85b764',
    scale: '3b',
    structuralClass: '3B-2VD',
    shards: 2,
    tensorCount: 243,
    exactParams: 3_834_051_618,
    payloadBytes: 7_672_297_608,
    totalFileBytes: 7_672_326_160,
    maxPositionEmbeddings: 8192,
    configScheduleParam: null,
    onDiskHasBernsteinTensors: true,
    includeArHead: false,
    nativeFamily: null,
    nativeNfe: null,
    configEosTokenId: 2,
    generationConfigEosTokenId: 11,
    tokenizerEosToken: '<|im_end|>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugA', 'BugC', 'BugE', 'BugF'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 1 (3B-2VD, max_pos=8192 YaRN 0.50): Bug A legacy fallback, Bug C breaks stop_strings=["<|im_end|>"], Bug F config eos_token_id=2 vs. gen_cfg=11.',
  }),
  Object.freeze({
    index: 3,
    repoId: 'nvidia/Nemotron-Labs-Sigma-8B',
    shortName: 'Sigma-8B',
    pinnedCommitSha: 'a9f90c4f4fe930d22d47756303237365b5d767f5',
    scale: '8b',
    structuralClass: '8B-2VD',
    shards: 4,
    tensorCount: 315,
    exactParams: 8_492_044_322,
    payloadBytes: 16_988_283_016,
    totalFileBytes: 16_988_320_200,
    maxPositionEmbeddings: 4096,
    configScheduleParam: null,
    onDiskHasBernsteinTensors: true,
    includeArHead: false,
    nativeFamily: null,
    nativeNfe: null,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugA', 'BugC', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 2 (8B-2VD): strips ar_head; config.json omits schedule_parameterization (Bug A drops trained Bernstein endpoints to [-3.0, 6.0]).',
  }),
  Object.freeze({
    index: 4,
    repoId: 'nvidia/Nemotron-Labs-Sigma-8B-instruct',
    shortName: 'Sigma-8B-instruct',
    pinnedCommitSha: 'e5aab187fd3312cdaebe3335e29a757eb52470ba',
    scale: '8b',
    structuralClass: '8B-2VD',
    shards: 4,
    tensorCount: 315,
    exactParams: 8_492_044_322,
    payloadBytes: 16_988_283_016,
    totalFileBytes: 16_988_320_200,
    maxPositionEmbeddings: 8192,
    configScheduleParam: null,
    onDiskHasBernsteinTensors: true,
    includeArHead: false,
    nativeFamily: null,
    nativeNfe: null,
    configEosTokenId: 2,
    generationConfigEosTokenId: 11,
    tokenizerEosToken: '<|im_end|>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugA', 'BugC', 'BugE', 'BugF'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 2 (8B-2VD, max_pos=8192 YaRN 0.50): Bug A legacy fallback, Bug C breaks stop_strings=["<|im_end|>"], Bug F config eos_token_id=2 vs. gen_cfg=11.',
  }),
  Object.freeze({
    index: 5,
    repoId: 'nvidia/Nemotron-Labs-Sigma-distill-spec-3B',
    shortName: 'Sigma-distill-spec-3B',
    pinnedCommitSha: '9769b2d388000e0ff61736d26359074efbf0dc9d',
    scale: '3b',
    structuralClass: '3B-3VD',
    shards: 2,
    tensorCount: 244,
    exactParams: 4_236_704_802,
    payloadBytes: 8_477_603_976,
    totalFileBytes: 8_477_632_640,
    maxPositionEmbeddings: 4096,
    configScheduleParam: 'projected_bernstein',
    onDiskHasBernsteinTensors: true,
    includeArHead: true,
    nativeFamily: 'phased_dmd',
    nativeNfe: 2,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'off',
    bugs: Object.freeze(['BugB', 'BugC', 'BugD', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 3 (3B-3VD): acceptance-tuned zero-LoRA self-speculation checkpoint; Bug D leaves replaid_selfcond=true in config.json despite self_conditioning="off".',
  }),
  Object.freeze({
    index: 6,
    repoId: 'nvidia/Nemotron-Labs-Sigma-distill-3B-nfe2',
    shortName: 'Sigma-distill-3B-nfe2',
    pinnedCommitSha: '8d46a9446b3c1b470c9c6e2807501af5a5eaff2a',
    scale: '3b',
    structuralClass: '3B-3VD',
    shards: 2,
    tensorCount: 244,
    exactParams: 4_236_704_802,
    payloadBytes: 8_477_603_976,
    totalFileBytes: 8_477_632_640,
    maxPositionEmbeddings: 4096,
    configScheduleParam: 'projected_bernstein',
    onDiskHasBernsteinTensors: true,
    includeArHead: true,
    nativeFamily: 'phased_dmd',
    nativeNfe: 2,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugB', 'BugC', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 3 (3B-3VD): 2-phase DMD with ar_head; Bug B leaks edm_sigma + score_temp=0.75 in HF generate().',
  }),
  Object.freeze({
    index: 7,
    repoId: 'nvidia/Nemotron-Labs-Sigma-distill-3B-nfe4',
    shortName: 'Sigma-distill-3B-nfe4',
    pinnedCommitSha: '02645ab05fb00d5e6bbfaec953fabfc2a6b572e6',
    scale: '3b',
    structuralClass: '3B-3VD',
    shards: 2,
    tensorCount: 244,
    exactParams: 4_236_704_802,
    payloadBytes: 8_477_603_976,
    totalFileBytes: 8_477_632_640,
    maxPositionEmbeddings: 4096,
    configScheduleParam: 'projected_bernstein',
    onDiskHasBernsteinTensors: true,
    includeArHead: true,
    nativeFamily: 'phased_dmd',
    nativeNfe: 4,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugB', 'BugC', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 3 (3B-3VD): 4-phase DMD with ar_head; Bug B leaks edm_sigma + score_temp=0.75 in HF generate().',
  }),
  Object.freeze({
    index: 8,
    repoId: 'nvidia/Nemotron-Labs-Sigma-distill-3B-nfe8',
    shortName: 'Sigma-distill-3B-nfe8',
    pinnedCommitSha: 'd9b15e40951002682dadab206756125ed9348941',
    scale: '3b',
    structuralClass: '3B-3VD',
    shards: 2,
    tensorCount: 244,
    exactParams: 4_236_704_802,
    payloadBytes: 8_477_603_976,
    totalFileBytes: 8_477_632_640,
    maxPositionEmbeddings: 4096,
    configScheduleParam: 'projected_bernstein',
    onDiskHasBernsteinTensors: true,
    includeArHead: true,
    nativeFamily: 'phased_dmd',
    nativeNfe: 8,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugB', 'BugC', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 3 (3B-3VD): 8-phase DMD with ar_head; Bug B leaks edm_sigma + score_temp=0.75 in HF generate().',
  }),
  Object.freeze({
    index: 9,
    repoId: 'nvidia/Nemotron-Labs-Sigma-distill-3B-nfe16',
    shortName: 'Sigma-distill-3B-nfe16',
    pinnedCommitSha: '7c3fcfeda4494ec7055e151fa7678854f2ff5ab0',
    scale: '3b',
    structuralClass: '3B-3VD',
    shards: 2,
    tensorCount: 244,
    exactParams: 4_236_704_802,
    payloadBytes: 8_477_603_976,
    totalFileBytes: 8_477_632_640,
    maxPositionEmbeddings: 4096,
    configScheduleParam: 'projected_bernstein',
    onDiskHasBernsteinTensors: true,
    includeArHead: true,
    nativeFamily: 'phased_dmd',
    nativeNfe: 16,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugB', 'BugC', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 3 (3B-3VD): 16-phase DMD with ar_head; Bug B leaks edm_sigma + score_temp=0.75 in HF generate().',
  }),
  Object.freeze({
    index: 10,
    repoId: 'nvidia/Nemotron-Labs-Sigma-distill-spec-8B',
    shortName: 'Sigma-distill-spec-8B',
    pinnedCommitSha: 'b4556e2faac8beb98270ae75470378433a0bc6b3',
    scale: '8b',
    structuralClass: '8B-3VD',
    shards: 4,
    tensorCount: 316,
    exactParams: 9_028_915_234,
    payloadBytes: 18_062_024_840,
    totalFileBytes: 18_062_062_120,
    maxPositionEmbeddings: 4096,
    configScheduleParam: 'projected_bernstein',
    onDiskHasBernsteinTensors: true,
    includeArHead: true,
    nativeFamily: 'phased_dmd',
    nativeNfe: 2,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'off',
    bugs: Object.freeze(['BugB', 'BugC', 'BugD', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 4 (8B-3VD): acceptance-tuned zero-LoRA self-speculation checkpoint; Bug D leaves replaid_selfcond=true in config.json despite self_conditioning="off".',
  }),
  Object.freeze({
    index: 11,
    repoId: 'nvidia/Nemotron-Labs-Sigma-distill-8B-nfe2',
    shortName: 'Sigma-distill-8B-nfe2',
    pinnedCommitSha: '141681e7aa22d68d04ac8714f4869794f59820e7',
    scale: '8b',
    structuralClass: '8B-3VD',
    shards: 4,
    tensorCount: 316,
    exactParams: 9_028_915_234,
    payloadBytes: 18_062_024_840,
    totalFileBytes: 18_062_062_120,
    maxPositionEmbeddings: 4096,
    configScheduleParam: 'projected_bernstein',
    onDiskHasBernsteinTensors: true,
    includeArHead: true,
    nativeFamily: 'phased_dmd',
    nativeNfe: 2,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugB', 'BugC', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 4 (8B-3VD): 2-phase DMD with ar_head; Bug B leaks edm_sigma + score_temp=0.75 in HF generate().',
  }),
  Object.freeze({
    index: 12,
    repoId: 'nvidia/Nemotron-Labs-Sigma-distill-8B-nfe4',
    shortName: 'Sigma-distill-8B-nfe4',
    pinnedCommitSha: '695772582b6594effa7b9ac7ca4aae5ee67d010c',
    scale: '8b',
    structuralClass: '8B-3VD',
    shards: 4,
    tensorCount: 316,
    exactParams: 9_028_915_234,
    payloadBytes: 18_062_024_840,
    totalFileBytes: 18_062_062_120,
    maxPositionEmbeddings: 4096,
    configScheduleParam: 'projected_bernstein',
    onDiskHasBernsteinTensors: true,
    includeArHead: true,
    nativeFamily: 'phased_dmd',
    nativeNfe: 4,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugB', 'BugC', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 4 (8B-3VD): 4-phase DMD with ar_head; Bug B leaks edm_sigma + score_temp=0.75 in HF generate().',
  }),
  Object.freeze({
    index: 13,
    repoId: 'nvidia/Nemotron-Labs-Sigma-distill-8B-nfe8',
    shortName: 'Sigma-distill-8B-nfe8',
    pinnedCommitSha: '9d056a141d1012cc31d58c26ac8ea8bfd1605b5b',
    scale: '8b',
    structuralClass: '8B-3VD',
    shards: 4,
    tensorCount: 316,
    exactParams: 9_028_915_234,
    payloadBytes: 18_062_024_840,
    totalFileBytes: 18_062_062_120,
    maxPositionEmbeddings: 4096,
    configScheduleParam: 'projected_bernstein',
    onDiskHasBernsteinTensors: true,
    includeArHead: true,
    nativeFamily: 'phased_dmd',
    nativeNfe: 8,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugB', 'BugC', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 4 (8B-3VD): 8-phase DMD with ar_head; Bug B leaks edm_sigma + score_temp=0.75 in HF generate().',
  }),
  Object.freeze({
    index: 14,
    repoId: 'nvidia/Nemotron-Labs-Sigma-distill-8B-nfe16',
    shortName: 'Sigma-distill-8B-nfe16',
    pinnedCommitSha: '08df30fa5e48cfdfe62e3f64687b5e0e71dd84bd',
    scale: '8b',
    structuralClass: '8B-3VD',
    shards: 4,
    tensorCount: 316,
    exactParams: 9_028_915_234,
    payloadBytes: 18_062_024_840,
    totalFileBytes: 18_062_062_120,
    maxPositionEmbeddings: 4096,
    configScheduleParam: 'projected_bernstein',
    onDiskHasBernsteinTensors: true,
    includeArHead: true,
    nativeFamily: 'phased_dmd',
    nativeNfe: 16,
    configEosTokenId: 2,
    generationConfigEosTokenId: 2,
    tokenizerEosToken: '</s>',
    configSelfCond: true,
    generationSelfCond: 'on',
    bugs: Object.freeze(['BugB', 'BugC', 'BugE'] as const),
    license: 'nvidia-nemotron-open-model-license',
    gated: false,
    notes:
      'Class 4 (8B-3VD): 16-phase DMD with ar_head; Bug B leaks edm_sigma + score_temp=0.75 in HF generate().',
  }),
]);

// ============================================================================
// EQUAL-NUMBER DISAMBIGUATION MAP (`32`, `128`, `4096`, `8`, AUDIT §3.2)
// ============================================================================

export const SIGMA_EQUAL_NUMBER_DISAMBIGUATION: readonly SigmaEqualNumberEntry[] = Object.freeze([
  Object.freeze({
    value: 32,
    formattedValue: '32',
    meanings: Object.freeze([
      Object.freeze({
        symbol: 'H_q',
        label: 'Query attention heads',
        context: 'Shared across both 3B and 8B production backbones (GQA 32Q / 8KV).',
        citation: 'arxiv.tex:1477, 1480',
      }),
      Object.freeze({
        symbol: "L'",
        label: 'Diffusion block length (block_size)',
        context: 'Canonical production diffusion window width (`L\'=8` in miniature).',
        citation: 'arxiv.tex:482; config.json',
      }),
      Object.freeze({
        symbol: 'm_f',
        label: 'Sinusoidal log-spaced frequencies',
        context: 'Half of 64D Layer-0 time embedding (`d_sin = 2 * m_f = 64`).',
        citation: 'arxiv.tex:1491; modeling:358-361',
      }),
      Object.freeze({
        symbol: 'P_B',
        label: 'Bernstein polynomial degree',
        context: 'Simplex increment count for `projected_bernstein` FP64 De Casteljau schedule.',
        citation: 'arxiv.tex:1613-1616; modeling:252-289',
      }),
      Object.freeze({
        symbol: 'beta_fast',
        label: 'DeepSeek-V3 YaRN beta_fast threshold',
        context: 'Upper wavelength ramp boundary for YaRN rotary frequency blending.',
        citation: 'modeling:34-65; config.json',
      }),
    ]),
    disambiguationWarning:
      'Never conflate head count H_q, block length L\', sinusoidal count m_f, Bernstein degree P_B, and YaRN beta_fast.',
  }),
  Object.freeze({
    value: 128,
    formattedValue: '128',
    meanings: Object.freeze([
      Object.freeze({
        symbol: 'd_h',
        label: 'Per-head attention dimension',
        context: 'Shared across both 3B and 8B (`d_q = 32 * 128 = 4096`, `d_kv = 8 * 128 = 1024`).',
        citation: 'arxiv.tex:1477, 1480-1481',
      }),
      Object.freeze({
        symbol: 'r',
        label: 'Mode C trained drafter Q,V LoRA rank',
        context: 'Paper Pass-1-only LoRA rank (`r=2` in miniature; absent in HF zero-LoRA).',
        citation: 'arxiv.tex:4757',
      }),
      Object.freeze({
        symbol: 'K_diff',
        label: 'Mode D stratified interior MC draws',
        context: 'Stratified draws `t_k = (k + u)/128` for FP64 NELBO diffusion loss.',
        citation: 'arxiv.tex:1742-1900',
      }),
      Object.freeze({
        symbol: "T_max / L'",
        label: 'Base sequence block count',
        context: 'Exact `4096 / 32 = 128` diffusion blocks per base context window.',
        citation: 'config.json',
      }),
      Object.freeze({
        symbol: 'W_KL',
        label: 'Acceptance-training KL retention window',
        context: 'Last 128 positions (`32` draft + `96` context) for read-only A-71 spotlight.',
        citation: 'arxiv.tex:4943',
      }),
    ]),
    disambiguationWarning:
      'Never conflate head dim d_h, Mode C LoRA rank r, Mode D interior draws K_diff, block count, and KL window.',
  }),
  Object.freeze({
    value: 4096,
    formattedValue: '4,096',
    meanings: Object.freeze([
      Object.freeze({
        symbol: 'd_q',
        label: 'Query projection width (H_q * d_h)',
        context: 'Shared by BOTH 3B (`4/3 * d`, non-square!) and 8B (`1.0 * d`, square!).',
        citation: 'safetensors q_proj [4096, d]',
      }),
      Object.freeze({
        symbol: 'd_2',
        label: '8B residual hidden width',
        context: 'Config C2 hidden size (`d_1 = 3072 != d_q` on 3B!).',
        citation: 'arxiv.tex:1480; config.json',
      }),
      Object.freeze({
        symbol: 'T_max^base',
        label: 'Base / distill max context window',
        context: 'Max sequence length on base & distilled checkpoints (instruct uses 8,192).',
        citation: 'config.json',
      }),
    ]),
    disambiguationWarning:
      'On 3B, d_q = 4,096 strictly exceeds hidden width d = 3,072 (non-square Q/O projections).',
  }),
  Object.freeze({
    value: 8,
    formattedValue: '8',
    meanings: Object.freeze([
      Object.freeze({
        symbol: 'H_kv',
        label: 'Key/value GQA head count',
        context: 'Exact 4:1 GQA ratio against H_q = 32 on both 3B and 8B.',
        citation: 'arxiv.tex:1477, 1480-1481',
      }),
      Object.freeze({
        symbol: 'K_rec',
        label: 'Mode D minimum-noise t=0 reconstruction draws',
        context: 'Draws from q(z_0 | r) at finite learned gamma_0 (exact 16:1 ratio vs. K_diff=128).',
        citation: 'arxiv.tex:1742-1900',
      }),
      Object.freeze({
        symbol: 'S_min',
        label: 'Smallest swept commit stride',
        context: 'Minimum block commit stride swept in paper ablation (`S <= L\'`).',
        citation: 'arxiv.tex:3070',
      }),
    ]),
    disambiguationWarning:
      'Never conflate KV head count H_kv, Mode D reconstruction draw count K_rec, and commit stride S_min.',
  }),
]);

// ============================================================================
// MULTI-PRECISION STRATIGRAPHY MATRIX (APP. C `arxiv.tex:1495` VS. HF 42 SHARDS, §7.1)
// ============================================================================

export const SIGMA_PRECISION_STRATIGRAPHY: readonly SigmaPrecisionStratigraphyRow[] = Object.freeze([
  Object.freeze({
    id: 'backbone_and_heads',
    operatorGroup: 'Backbone weights & GEMMs (incl. ar_head, diffusion_head)',
    paperMsSusReg: 'BF16 storage & compute',
    paperUnregPreg: 'BF16 storage & compute',
    hfSafetensorsAndModeling: 'BF16 on disk (240-313 tensors); BF16 GEMMs (_enc_dtype)',
    tag: 'VERIFIED-CANONICAL',
    divergenceNote: 'Paper App. C and shipped HF shards agree on BF16 backbone and vocabulary heads.',
    citation: 'arxiv.tex:1495; 42/42 safetensors headers',
  }),
  Object.freeze({
    id: 'aux_f32_core',
    operatorGroup: 'Continuous embeddings E, Bernstein schedule increments, gamma_bounds endpoints',
    paperMsSusReg: 'FP32 storage',
    paperUnregPreg: 'BF16 storage',
    hfSafetensorsAndModeling:
      'F32 on disk (3 tensors = 2,097,186 params / 8,388,744 B); Bug E: README .to(bfloat16) downcasts these before runtime .float() upcast',
    tag: 'IMPL-SPECIFIC',
    divergenceNote:
      'Only 3 aux tensors are stored in F32 on disk across all 42 shards; whole-module .to(torch.bfloat16) in README quickstart silently truncates them (Bug E / S21).',
    citation: 'arxiv.tex:1495; 42/42 safetensors headers; README.md',
  }),
  Object.freeze({
    id: 'aux_l0_linears',
    operatorGroup: 'Layer-0 continuous front-end linears (A_z, A_c, A_t)',
    paperMsSusReg: 'FP32 storage (App. C arxiv.tex:1495)',
    paperUnregPreg: 'BF16 storage',
    hfSafetensorsAndModeling:
      'BF16 on disk (3 tensors), upcast to FP32 at Layer-0 forward (.weight.float()), then cast to BF16 at Layer-1 entry weir',
    tag: 'IMPL-SPECIFIC',
    divergenceNote:
      'Genuine divergence between App. C (all aux FP32) and shipped 42/42 HF shards (3 F32 + 3 BF16 split). Note §5.1 in arxiv.tex is ODE Sampler, not precision!',
    citation: 'arxiv.tex:1495; modeling:473, 477, 481, 485-486',
  }),
  Object.freeze({
    id: 'l0_and_output_prior_compute',
    operatorGroup: 'Embedding normalization, corruption, Layer-0 assembly, Op-LogitPost',
    paperMsSusReg: 'FP32 compute',
    paperUnregPreg: 'FP32 compute',
    hfSafetensorsAndModeling: 'FP32 compute (modeling:354, 472, 490-494)',
    tag: 'VERIFIED-CANONICAL',
    divergenceNote:
      'All Layer-0 front-end arithmetic and default-ON Op-LogitPost matched-filter logits execute in FP32.',
    citation: 'arxiv.tex:1495; modeling:354, 472, 490-494',
  }),
  Object.freeze({
    id: 'schedule_carried_z_nelbo',
    operatorGroup: 'Schedule arithmetic, carried noisy latent z_t, Mode D NELBO accumulation',
    paperMsSusReg: 'FP64',
    paperUnregPreg: 'FP64',
    hfSafetensorsAndModeling: 'FP64 carried z and gamma_bounds (modeling:339, 701-702); Mode D absent in HF',
    tag: 'VERIFIED-CANONICAL',
    divergenceNote:
      'FP64 prevents FP32 De Casteljau binomial blowup (-31,578) and non-Sterbenz negative Delta_var cliffs.',
    citation: 'arxiv.tex:1495; modeling:339, 701-702',
  }),
  Object.freeze({
    id: 'gen_eval_aux_cast',
    operatorGroup: 'Generative-eval auxiliary weight cast',
    paperMsSusReg: 'Ambiguous (arxiv.tex:2792 "BF16 weights" vs. 4768 "FP32 diffusion params")',
    paperUnregPreg: 'BF16',
    hfSafetensorsAndModeling: 'Controlled by caller .to(...) cast in HF (S28)',
    tag: 'UNRESOLVED-DISCREPANCY',
    divergenceNote:
      'Internal TeX ambiguity logged in S28; zero fabricated BF16 trajectory-divergence claims permitted.',
    citation: 'arxiv.tex:1495, 2792, 4768',
  }),
]);

// ============================================================================
// MANDATORY DUAL-SCALE RATIO DISCLOSURE TABLE (EXACT §10.3 VALUES, GUARD #4)
// ============================================================================

const MINI_C1_NBB = 26 * (2 * 24 + 2 * 24 * 32 + 2 * 24 * 8 + 3 * 24 * 72) + 24; // 185,976
const MINI_C2_NBB = 34 * (2 * 32 + 2 * 32 * 32 + 2 * 32 * 8 + 3 * 32 * 112) + 32; // 454,816
const MINI_C1_3VD = 3 * 256 * 24; // 18,432
const MINI_C2_3VD = 3 * 256 * 32; // 24,576
const MINI_C1_AUX = 256 * 16 + 32 + 2 + 24 * 16 + 24 * 16 + 24 * 64; // 6,434
const MINI_C2_AUX = 256 * 16 + 32 + 2 + 32 * 16 + 32 * 16 + 32 * 64; // 7,202
const MINI_C1_CBB = 26 * (4 * 24 * 32 + 4 * 24 * 8 + 6 * 24 * 72); // 369,408
const MINI_C2_CBB = 34 * (4 * 32 * 32 + 4 * 32 * 8 + 6 * 32 * 112); // 905,216
const MINI_C1_TCROSS = (MINI_C1_CBB + 2 * 24 * 256) / (4 * 26 * 32); // 114.69230769...
const MINI_C2_TCROSS = (MINI_C2_CBB + 2 * 32 * 256) / (4 * 34 * 32); // 211.76470588...

export const SIGMA_DUAL_SCALE_RATIOS: readonly SigmaDualScaleRatioRow[] = Object.freeze([
  Object.freeze({
    id: 'de_over_d',
    label: 'Latent-to-Hidden Width Ratio (d_e / d)',
    formula: 'd_e / d',
    prod3b: '0.52%',
    prod8b: '0.39%',
    miniC1: '66.67%',
    miniC2: '50.00%',
    prod3bNumeric: 16 / 3072,
    prod8bNumeric: 16 / 4096,
    miniC1Numeric: 16 / 24,
    miniC2Numeric: 16 / 32,
    denominatorNote: 'Exact hidden width d (`3072/4096` prod vs. `24/32` mini).',
    disclosureNote: 'd_e = 16 is preserved 1:1 with production while d is narrowed for interactive browser execution.',
  }),
  Object.freeze({
    id: 'v_over_d',
    label: 'Vocab-to-Hidden Expansion (V / d)',
    formula: 'V / d',
    prod3b: '42.67x',
    prod8b: '32.00x',
    miniC1: '10.67x',
    miniC2: '8.00x',
    prod3bNumeric: 131072 / 3072,
    prod8bNumeric: 131072 / 4096,
    miniC1Numeric: 256 / 24,
    miniC2Numeric: 256 / 32,
    denominatorNote: 'Untied vocabulary V (`131,072` prod vs. `256` mini) divided by hidden width d.',
    disclosureNote: 'FullDepth-Narrow preserves strong V >> d hourglass expansion (2x closer to prod than wider miniatures).',
  }),
  Object.freeze({
    id: 'dsin_over_d',
    label: 'Time-Embedding-to-Hidden Ratio (d_sin / d)',
    formula: 'd_sin / d',
    prod3b: '0.021',
    prod8b: '0.016',
    miniC1: '2.67',
    miniC2: '2.00',
    prod3bNumeric: 64 / 3072,
    prod8bNumeric: 64 / 4096,
    miniC1Numeric: 64 / 24,
    miniC2Numeric: 64 / 32,
    denominatorNote: 'Exact 64D sinusoidal Layer-0 embedding (`m_f = 32` frequencies) preserved 1:1.',
    disclosureNote: 'Exact 64D frequency spectrum is preserved unmodified on Layer 0.',
  }),
  Object.freeze({
    id: 'aux_share_whole_model',
    label: 'Aux Share — Whole Dual-Head Model',
    formula: 'Aux / (N_bb + 3*V*d + Aux)',
    prod3b: '0.0565%',
    prod8b: '0.0276%',
    miniC1: '3.052%',
    miniC2: '1.480%',
    prod3bNumeric: 2_392_098 / 4_236_704_802,
    prod8bNumeric: 2_490_402 / 9_028_915_234,
    miniC1Numeric: MINI_C1_AUX / (MINI_C1_NBB + MINI_C1_3VD + MINI_C1_AUX),
    miniC2Numeric: MINI_C2_AUX / (MINI_C2_NBB + MINI_C2_3VD + MINI_C2_AUX),
    denominatorNote:
      'Whole 3VD dual-head denominator (`N_bb + 3Vd + Aux`); explicitly separated from diffusion_head (9.50% / 5.95%).',
    disclosureNote: 'Guard #4: always label whole-model denominator beside vocab+aux denominator.',
  }),
  Object.freeze({
    id: 'aux_share_vocab_aux',
    label: 'Aux Share — Vocab + Aux Group',
    formula: 'Aux / (3*V*d + Aux)',
    prod3b: '0.1976%',
    prod8b: '0.1544%',
    miniC1: '25.87%',
    miniC2: '22.66%',
    prod3bNumeric: 2_392_098 / (3 * 402_653_184 + 2_392_098),
    prod8bNumeric: 2_490_402 / (3 * 536_870_912 + 2_490_402),
    miniC1Numeric: MINI_C1_AUX / (MINI_C1_3VD + MINI_C1_AUX),
    miniC2Numeric: MINI_C2_AUX / (MINI_C2_3VD + MINI_C2_AUX),
    denominatorNote: 'Vocab+Aux subgroup denominator (`3Vd + Aux`, excluding backbone N_bb).',
    disclosureNote: 'Guard #4: miniature Aux share is inflated because d_e=16 and d_sin=64 stay at full production dimension.',
  }),
  Object.freeze({
    id: 'head_to_backbone_flops',
    label: 'Readout Head-to-Backbone FLOP Ratio (2*d*V / C_bb)',
    formula: '2 * d * V / C_bb',
    prod3b: '13.31%',
    prod8b: '7.24%',
    miniC1: '3.33%',
    miniC2: '1.81%',
    prod3bNumeric: (2 * 3072 * 131072) / PROD_3B_CBB,
    prod8bNumeric: (2 * 4096 * 131072) / PROD_8B_CBB,
    miniC1Numeric: (2 * 24 * 256) / MINI_C1_CBB,
    miniC2Numeric: (2 * 32 * 256) / MINI_C2_CBB,
    denominatorNote: 'Backbone dense projection FLOP coefficient C_bb (excluding 2d RMSNorm).',
    disclosureNote: 'Spec-Scale Formula Engine shows exact production 13.31% / 7.24% head weight alongside miniature.',
  }),
  Object.freeze({
    id: 'drafter_head_share',
    label: 'Mode C Drafter Head Share (W_out,2^draft / Drafter)',
    formula: 'V*d / (N_L * r * (2*d + d_q + d_kv) + V*d)',
    prod3b: '91.48%',
    prod8b: '90.26%',
    miniC1: '57.31%',
    miniC2: '53.67%',
    prod3bNumeric: 402_653_184 / 440_139_776,
    prod8bNumeric: 536_870_912 / 594_804_736,
    miniC1Numeric: (256 * 24) / (26 * 2 * (48 + 32 + 8) + 256 * 24),
    miniC2Numeric: (256 * 32) / (34 * 2 * (64 + 32 + 8) + 256 * 32),
    denominatorNote: 'Paper trained drafter total (`Q,V` LoRA + W_out,2^draft; 0 LoRA on HF distill-spec-*).',
    disclosureNote: 'Badged [SPEC EXTRAP: 91.48% / 90.26%] in View 6 because production V dominates drafter params.',
  }),
  Object.freeze({
    id: 'lora_rank_ratio',
    label: 'Mode C LoRA Rank Ratio (r / d)',
    formula: 'r / d',
    prod3b: '1/24 (4.17%)',
    prod8b: '1/32 (3.13%)',
    miniC1: '1/12 (8.33%)',
    miniC2: '1/16 (6.25%)',
    prod3bNumeric: 128 / 3072,
    prod8bNumeric: 128 / 4096,
    miniC1Numeric: 2 / 24,
    miniC2Numeric: 2 / 32,
    denominatorNote: 'Paper Pass-1-only Q,V LoRA rank r (`128` prod vs. `2` mini).',
    disclosureNote: 'Exact 4:3 C1:C2 rank-ratio scaling preserved.',
  }),
  Object.freeze({
    id: 'head_dim',
    label: 'Attention Head Dimension (d_h)',
    formula: 'd_h',
    prod3b: '128 (64 RoPE planes)',
    prod8b: '128 (64 RoPE planes)',
    miniC1: '4 (2 RoPE planes)',
    miniC2: '4 (2 RoPE planes)',
    prod3bNumeric: 128,
    prod8bNumeric: 128,
    miniC1Numeric: 4,
    miniC2Numeric: 4,
    denominatorNote: 'Per-head width; mini preserves 2 distinct RoPE octaves (omega_0=1.0, omega_1=1e-3).',
    disclosureNote: 'Full 64-plane DeepSeek-V3 YaRN spectra are computed analytically in the Spec-Scale Formula Engine.',
  }),
  Object.freeze({
    id: 'kv_to_latent_ratio',
    label: 'Per-Token KV-to-Latent Element Ratio',
    formula: '2 * N_L * d_kv / d_e',
    prod3b: '3,328x',
    prod8b: '4,352x',
    miniC1: '26x',
    miniC2: '34x',
    prod3bNumeric: 3328,
    prod8bNumeric: 4352,
    miniC1Numeric: 26,
    miniC2Numeric: 34,
    denominatorNote: 'Element count ratio (`2 * N_L * d_kv` persistent KV floats vs. `d_e = 16` latent floats); byte ratio further parameterized by b_hist in {1, 2, 4} B.',
    disclosureNote: 'Preserves exact 26:34 depth scaling between 3B and 8B.',
  }),
  Object.freeze({
    id: 't_cross_backbone',
    label: 'Backbone-Only Attention Crossover (T_cross,bb)',
    formula: 'C_bb / (4 * N_L * d_q)',
    prod3b: '14,208',
    prod8b: '26,624',
    miniC1: '111',
    miniC2: '208',
    prod3bNumeric: 14208,
    prod8bNumeric: 26624,
    miniC1Numeric: 111,
    miniC2Numeric: 208,
    denominatorNote: 'Prefix length T where attention pairs equal backbone dense GEMM FLOPs (excl. head).',
    disclosureNote: 'Annotated explicitly beside full dense+head T_cross in View 7.',
  }),
  Object.freeze({
    id: 't_cross_full_dense_head',
    label: 'Full Dense+Head Crossover (T_cross)',
    formula: '(C_bb + 2*d*V) / (4 * N_L * d_q)',
    prod3b: '16,098.46 (ceil 16,099)',
    prod8b: '28,551.53 (ceil 28,552)',
    miniC1: '114.69 (ceil 115)',
    miniC2: '211.76 (ceil 212)',
    prod3bNumeric: PROD_3B_TCROSS_FULL,
    prod8bNumeric: PROD_8B_TCROSS_FULL,
    miniC1Numeric: MINI_C1_TCROSS,
    miniC2Numeric: MINI_C2_TCROSS,
    denominatorNote: 'Includes single 2*d*V readout projection; renders cleanly on View 7 Spec-Scale Mirror to T = 65,536.',
    disclosureNote: 'Both 3B and 8B crossovers lie comfortably inside the T = 65,536 production mirror.',
  }),
  Object.freeze({
    id: 't_cross_packed_m3',
    label: 'Packed M3 Doubled Crossover (2 * T_cross)',
    formula: '2 * (C_bb + 2*d*V) / (4 * N_L * d_q)',
    prod3b: '32,196.92 (ceil 32,197)',
    prod8b: '57,103.06 (ceil 57,104)',
    miniC1: '229.38',
    miniC2: '423.53',
    prod3bNumeric: 2 * PROD_3B_TCROSS_FULL,
    prod8bNumeric: 2 * PROD_8B_TCROSS_FULL,
    miniC1Numeric: 2 * MINI_C1_TCROSS,
    miniC2Numeric: 2 * MINI_C2_TCROSS,
    denominatorNote: '1x prefix conservation in packed M3 halves prefix attention per active CFG row, doubling T_cross.',
    disclosureNote: 'Both 32,196.92 (3B) and 57,103.06 (8B) sit cleanly below T = 65,536.',
  }),
]);

// ============================================================================
// LAYER-N_L 10-OPERATOR CONSUMER-REACHABILITY TABLE (AUDIT §5.2)
// ============================================================================

export const SIGMA_LAYER_NL_OPERATORS: readonly SigmaLayerNLOperatorRow[] = Object.freeze([
  Object.freeze({
    opIndex: 1,
    opName: 'Op-Norm_1 (Pre-Attention RMSNorm)',
    statusM4HistoryM1: 'LIVE',
    statusModeCRow0: 'LIVE',
    denseCostFormula: 'O(k_c * d)',
    isDenseProjection: false,
  }),
  Object.freeze({
    opIndex: 2,
    opName: 'W_K + RoPE on K^(N_L)',
    statusM4HistoryM1: 'LIVE',
    statusModeCRow0: 'LIVE',
    denseCostFormula: '2 * k_c * d * d_kv',
    isDenseProjection: true,
  }),
  Object.freeze({
    opIndex: 3,
    opName: 'W_V on V^(N_L)',
    statusM4HistoryM1: 'LIVE',
    statusModeCRow0: 'LIVE',
    denseCostFormula: '2 * k_c * d * d_kv',
    isDenseProjection: true,
  }),
  Object.freeze({
    opIndex: 4,
    opName: 'W_Q + RoPE on Q_R^(N_L)',
    statusM4HistoryM1: 'DEAD_PRUNABLE',
    statusModeCRow0: 'LIVE',
    denseCostFormula: '2 * k_c * d * d_q',
    isDenseProjection: true,
  }),
  Object.freeze({
    opIndex: 5,
    opName: 'R-query Scaled Dot-Product Attention',
    statusM4HistoryM1: 'DEAD_PRUNABLE',
    statusModeCRow0: 'LIVE',
    denseCostFormula: '4 * k_c * d_q * (T_prev + (k_c + 1)/2)',
    isDenseProjection: false,
  }),
  Object.freeze({
    opIndex: 6,
    opName: 'W_O + Residual 1',
    statusM4HistoryM1: 'DEAD_PRUNABLE',
    statusModeCRow0: 'LIVE',
    denseCostFormula: '2 * k_c * d * d_q',
    isDenseProjection: true,
  }),
  Object.freeze({
    opIndex: 7,
    opName: 'Op-Norm_2 (Pre-FFN RMSNorm)',
    statusM4HistoryM1: 'DEAD_PRUNABLE',
    statusModeCRow0: 'LIVE',
    denseCostFormula: 'O(k_c * d)',
    isDenseProjection: false,
  }),
  Object.freeze({
    opIndex: 8,
    opName: 'SwiGLU FFN (W_gate, W_up, W_down) + Residual 2',
    statusM4HistoryM1: 'DEAD_PRUNABLE',
    statusModeCRow0: 'LIVE',
    denseCostFormula: '6 * k_c * d * d_ff',
    isDenseProjection: true,
  }),
  Object.freeze({
    opIndex: 9,
    opName: 'Op-Norm_final (Terminal RMSNorm)',
    statusM4HistoryM1: 'DEAD_PRUNABLE',
    statusModeCRow0: 'LIVE',
    denseCostFormula: 'O(k_c * d)',
    isDenseProjection: false,
  }),
  Object.freeze({
    opIndex: 10,
    opName: 'Head1 (ar_head) / Head2 (diffusion_head)',
    statusM4HistoryM1: 'DEAD_PRUNABLE',
    statusModeCRow0: 'LIVE',
    denseCostFormula: '2 * k_c * d * V',
    isDenseProjection: true,
  }),
]);

// ============================================================================
// `A-17` ZERO CONTRACTION-ROW HALVING TRUTH TABLE BUILDER (AUDIT §4.4)
// ============================================================================

export function buildSigmaA17RowContracts(blockSize: number): readonly SigmaA17RowContract[] {
  if (!Number.isInteger(blockSize) || blockSize < 1) {
    throw new RangeError(
      `Invalid Sigma blockSize ${String(blockSize)}: expected positive integer.`,
    );
  }
  return Object.freeze([
    Object.freeze({
      id: 'unguided_or_st',
      label: 'Unguided (w=1, tau=1) or Score Temp (ST, tau<1)',
      rowsWithoutScMultiplier: 1,
      rowsWithScMultiplier: 1,
      rowsWithoutSc: blockSize,
      rowsWithSc: blockSize,
      composable: true,
      composabilityNote: 'Canonical: ST is linear after p @ E_tilde.',
      citation: 'arxiv.tex:562-583',
    }),
    Object.freeze({
      id: 'emb_cfg_with_st',
      label: 'Embedding-space CFG (w>1) +/- ST',
      rowsWithoutScMultiplier: 2,
      rowsWithScMultiplier: 2,
      rowsWithoutSc: 2 * blockSize,
      rowsWithSc: 2 * blockSize,
      composable: true,
      composabilityNote: 'Canonical: reuses unsteered conditional e_c for e_fb.',
      citation: 'arxiv.tex:621',
    }),
    Object.freeze({
      id: 'prenorm_lcfg',
      label: 'Pre-norm Logit CFG (LCFG, w>1)',
      rowsWithoutScMultiplier: 1,
      rowsWithScMultiplier: 2,
      rowsWithoutSc: blockSize,
      rowsWithSc: 2 * blockSize,
      composable: false,
      composabilityNote:
        'ZERO halving under active SC: must run softmax + pE on both l_c (for e_fb) and l_guid; uncomposed with LT.',
      citation: 'arxiv.tex:2958',
    }),
    Object.freeze({
      id: 'prenorm_lt',
      label: 'Pre-norm Logit Temp (LT, T_logit<1, w=1)',
      rowsWithoutScMultiplier: 1,
      rowsWithScMultiplier: 2,
      rowsWithoutSc: blockSize,
      rowsWithSc: 2 * blockSize,
      composable: true,
      composabilityNote:
        'DOUBLED vs. ST under active SC: unsteered T_logit=1 softmax + pE branch is still required for e_fb.',
      citation: 'arxiv.tex:2966',
    }),
    Object.freeze({
      id: 'prenorm_lt_with_emb_cfg',
      label: 'Pre-norm LT + Embedding-space CFG',
      rowsWithoutScMultiplier: 2,
      rowsWithScMultiplier: 3,
      rowsWithoutSc: 2 * blockSize,
      rowsWithSc: 3 * blockSize,
      composable: true,
      composabilityNote:
        'Valid composition requiring 3*L\' contraction rows with active unsteered SC (or 2*L\' without SC).',
      citation: 'arxiv.tex:2952-3052',
    }),
  ]);
}

// ============================================================================
// MINIATURE 256-TOKEN VOCABULARY (`V = 256`, ZERO FORBIDDEN UI STRINGS)
// ============================================================================

/**
 * Clean 256-token miniature vocabulary preserving official Mistral-NeMo / Nemotron-H
 * special token IDs (`0: <pad>`, `1: <s>`, `2: </s>`, `10: <|im_start|>`, `11: <|im_end|>`,
 * `12..17` think/tool control tags) plus realistic English, math, diffusion, and code subwords.
 *
 * Strictly vetted: 256 unique entries, ZERO literal `Infinity`, `∞`, `NaN`, or `undefined` substrings.
 */
export const SIGMA_MINI_VOCAB: readonly string[] = Object.freeze([
  '<pad>',           // 0
  '<s>',             // 1
  '</s>',            // 2
  'system',          // 3
  'user',            // 4
  'assistant',       // 5
  'the',             // 6
  'of',              // 7
  'to',              // 8
  'in',              // 9
  '<|im_start|>',    // 10
  '<|im_end|>',      // 11
  '<think>',         // 12
  '</think>',        // 13
  '<tool_call>',     // 14
  '</tool_call>',    // 15
  '<tool_response>', // 16
  '</tool_response>',// 17
  '\n',              // 18
  'a',               // 19
  'an',              // 20
  'and',             // 21
  'or',              // 22
  'is',              // 23
  'are',             // 24
  'was',             // 25
  'be',              // 26
  'by',              // 27
  'for',             // 28
  'from',            // 29
  'with',            // 30
  'that',            // 31
  'this',            // 32
  'these',           // 33
  'those',           // 34
  'as',              // 35
  'at',              // 36
  'on',              // 37
  'over',            // 38
  'under',           // 39
  'into',            // 40
  'through',         // 41
  'between',         // 42
  'each',            // 43
  'every',           // 44
  'all',             // 45
  'both',            // 46
  'only',            // 47
  'not',             // 48
  'no',              // 49
  'if',              // 50
  'else',            // 51
  'then',            // 52
  'while',           // 53
  'when',            // 54
  'where',           // 55
  'which',           // 56
  'what',            // 57
  'how',             // 58
  'why',             // 59
  'can',             // 60
  'may',             // 61
  'must',            // 62
  'will',            // 63
  'model',           // 64
  'token',           // 65
  'tokens',          // 66
  'stream',          // 67
  'clean',           // 68
  'noisy',           // 69
  'latent',          // 70
  'state',           // 71
  'vector',          // 72
  'matrix',          // 73
  'tensor',          // 74
  'sphere',          // 75
  'unit',            // 76
  'ball',            // 77
  'cone',            // 78
  'disk',            // 79
  'plane',           // 80
  'basis',           // 81
  'angle',           // 82
  'phase',           // 83
  'norm',            // 84
  'radius',          // 85
  'scale',           // 86
  'weight',          // 87
  'layer',           // 88
  'depth',           // 89
  'width',           // 90
  'head',            // 91
  'query',           // 92
  'key',             // 93
  'value',           // 94
  'cache',           // 95
  'prefix',          // 96
  'block',           // 97
  'window',          // 98
  'slot',            // 99
  'stride',          // 100
  'mask',            // 101
  'causal',          // 102
  'dense',           // 103
  'sparse',          // 104
  'packed',          // 105
  'fused',           // 106
  'pruned',          // 107
  'live',            // 108
  'dead',            // 109
  'draft',           // 110
  'verify',          // 111
  'accept',          // 112
  'reject',          // 113
  'bonus',           // 114
  'round',           // 115
  'step',            // 116
  'steps',           // 117
  'grid',            // 118
  'time',            // 119
  'noise',           // 120
  'signal',          // 121
  'ratio',           // 122
  'prior',           // 123
  'logit',           // 124
  'logits',          // 125
  'prob',            // 126
  'entropy',         // 127
  'score',           // 128
  'temp',            // 129
  'guide',           // 130
  'steer',           // 131
  'ray',             // 132
  'shift',           // 133
  'carry',           // 134
  'commit',          // 135
  'evict',           // 136
  'retain',          // 137
  'append',          // 138
  'read',            // 139
  'write',           // 140
  'map',             // 141
  'reduce',          // 142
  'tile',            // 143
  'chunk',           // 144
  'slice',           // 145
  'yield',           // 146
  'cancel',          // 147
  'fork',            // 148
  'branch',          // 149
  'merge',           // 150
  'clone',           // 151
  'reset',           // 152
  'replay',          // 153
  'probe',           // 154
  'audit',           // 155
  'check',           // 156
  'proof',           // 157
  'bound',           // 158
  'loss',            // 159
  'energy',          // 160
  'mass',            // 161
  'tail',            // 162
  'rank',            // 163
  'mean',            // 164
  'var',             // 165
  'std',             // 166
  'sum',             // 167
  'dot',             // 168
  'max',             // 169
  'min',             // 170
  'exp',             // 171
  'log',             // 172
  'sin',             // 173
  'cos',             // 174
  'sqrt',            // 175
  'sigma',           // 176
  'alpha',           // 177
  'gamma',           // 178
  'kappa',           // 179
  'eta',             // 180
  'tau',             // 181
  'beta',            // 182
  'theta',           // 183
  'delta',           // 184
  'omega',           // 185
  'exact',           // 186
  'linear',          // 187
  'curved',          // 188
  'smooth',          // 189
  'stable',          // 190
  'local',           // 191
  'global',          // 192
  'static',          // 193
  'active',          // 194
  'frozen',          // 195
  'locked',          // 196
  'shared',          // 197
  'untied',          // 198
  'fixed',           // 199
  'open',            // 200
  'closed',          // 201
  'inner',           // 202
  'outer',           // 203
  'true',            // 204
  'false',           // 205
  'null',            // 206
  'zero',            // 207
  'one',             // 208
  'two',             // 209
  'four',            // 210
  'eight',           // 211
  'fn',              // 212
  'let',             // 213
  'const',           // 214
  'return',          // 215
  'async',           // 216
  'await',           // 217
  'type',            // 218
  'export',          // 219
  'import',          // 220
  'class',           // 221
  'struct',          // 222
  'loop',            // 223
  'break',           // 224
  'match',           // 225
  'case',            // 226
  'solve',           // 227
  'answer',          // 228
  'result',          // 229
  'error',           // 230
  'parity',          // 231
  'margin',          // 232
  'budget',          // 233
  'target',          // 234
  'source',          // 235
  '0',               // 236
  '1',               // 237
  '2',               // 238
  '3',               // 239
  '4',               // 240
  '5',               // 241
  '6',               // 242
  '7',               // 243
  '8',               // 244
  '9',               // 245
  '(',               // 246
  ')',               // 247
  '[',               // 248
  ']',               // 249
  '=',               // 250
  '+',               // 251
  '-',               // 252
  ':',               // 253
  ',',               // 254
  '.',               // 255
]);

// ============================================================================
// FROZEN EXECUTION COORDINATE CONSTRUCTOR & LOOKUP HELPERS
// ============================================================================

/**
 * Validates and constructs an immutable 9-axis `SigmaExecutionCoord` (`Audit §5.5`).
 */
export function createExecutionCoord(coord: SigmaExecutionCoord): SigmaExecutionCoord {
  const maxLayer = SIGMA_MINI_CONFIGS[coord.modelScale].numHiddenLayers;

  if (coord.weightHash.length === 0) {
    throw new RangeError('SigmaExecutionCoord requires a non-empty weightHash.');
  }
  if (coord.branchId.length === 0) {
    throw new RangeError('SigmaExecutionCoord requires a non-empty branchId.');
  }
  if (!Number.isInteger(coord.windowIndex) || coord.windowIndex < 0) {
    throw new RangeError(
      `Invalid SigmaExecutionCoord windowIndex ${String(coord.windowIndex)}: expected integer >= 0.`,
    );
  }
  if (!Number.isInteger(coord.stepIndex) || coord.stepIndex < 0) {
    throw new RangeError(
      `Invalid SigmaExecutionCoord stepIndex ${String(coord.stepIndex)}: expected integer >= 0.`,
    );
  }
  if (!Number.isFinite(coord.gamma)) {
    throw new RangeError(
      `Invalid SigmaExecutionCoord gamma ${String(coord.gamma)}: expected finite FP64 number.`,
    );
  }
  if (!Number.isInteger(coord.committedLen) || coord.committedLen < 0) {
    throw new RangeError(
      `Invalid SigmaExecutionCoord committedLen ${String(coord.committedLen)}: expected integer >= 0.`,
    );
  }
  if (
    !Number.isInteger(coord.kvMaterializedLen) ||
    coord.kvMaterializedLen < 0 ||
    coord.kvMaterializedLen > coord.committedLen
  ) {
    throw new RangeError(
      `Invalid SigmaExecutionCoord kvMaterializedLen ${String(coord.kvMaterializedLen)}: expected integer in [0, committedLen=${coord.committedLen}].`,
    );
  }
  if (!Number.isInteger(coord.layerIndex) || coord.layerIndex < 0 || coord.layerIndex > maxLayer) {
    throw new RangeError(
      `Invalid SigmaExecutionCoord layerIndex ${String(coord.layerIndex)} for scale ${coord.modelScale}: expected integer in [0, ${maxLayer}].`,
    );
  }
  if (!Number.isInteger(coord.slotIndex) || coord.slotIndex < 0) {
    throw new RangeError(
      `Invalid SigmaExecutionCoord slotIndex ${String(coord.slotIndex)}: expected integer >= 0.`,
    );
  }

  return Object.freeze({
    modelScale: coord.modelScale,
    weightHash: coord.weightHash,
    mode: coord.mode,
    windowIndex: coord.windowIndex,
    stepIndex: coord.stepIndex,
    gamma: coord.gamma,
    streamBranch: coord.streamBranch,
    committedLen: coord.committedLen,
    kvMaterializedLen: coord.kvMaterializedLen,
    layerIndex: coord.layerIndex,
    slotIndex: coord.slotIndex,
    branchId: coord.branchId,
    trajectorySource: coord.trajectorySource,
  });
}

export function getSigmaMiniConfig(scale: SigmaModelScale): SigmaMiniConfig {
  return SIGMA_MINI_CONFIGS[scale];
}

export function getSigmaProdConfig(scale: SigmaModelScale): SigmaProductionConfig {
  return SIGMA_PROD_CONFIGS[scale];
}

export function getSigmaSchedulePreset(id: SigmaSchedulePresetId): SigmaSchedulePreset {
  return SIGMA_SCHEDULE_PRESETS[id];
}

export function decodeSigmaToken(tokenId: number): string {
  if (Number.isInteger(tokenId) && tokenId >= 0 && tokenId < SIGMA_MINI_VOCAB.length) {
    return SIGMA_MINI_VOCAB[tokenId];
  }
  return SIGMA_MINI_VOCAB[SIGMA_PAD_TOKEN_ID];
}

export function decodeSigmaTokens(tokenIds: ArrayLike<number>): string[] {
  const out: string[] = new Array<string>(tokenIds.length);
  for (let i = 0; i < tokenIds.length; i++) {
    out[i] = decodeSigmaToken(tokenIds[i]);
  }
  return out;
}

// Pin by repository rather than list position. These are generation contracts,
// not a claim that the miniature has the corresponding production weights.
const DECEMBER_PINS: Readonly<Record<string, string>> = {
  'Sigma-3B': 'a1ce62ecb9fcc25e5cfba7eff81e3e6ee5173ebd',
  'Sigma-8B': '1ce07d33fb6af06b6d2bf8a60decd360f114caa8',
  'Sigma-3B-instruct': '82ec3a7ae90ae4b9d50311ae9cc055202b7d0f30',
  'Sigma-8B-instruct': 'cd032e1bb5e3890d285b0e30ea189ebd1f889f12',
  'Sigma-distill-3B-nfe2': '851fe8c57132f57efd2c90e9f0c787558cb47eeb',
  'Sigma-distill-3B-nfe4': 'c57bed9b80e3630c8f11f7c6e0df80884e9279b3',
  'Sigma-distill-3B-nfe8': '7aba5fd3190b026e21ac7864d27010ac2b4590cd',
  'Sigma-distill-3B-nfe16': '82add3b03306c79a5c339a51a8534abd3c96ab37',
  'Sigma-distill-8B-nfe2': '22b79cc558b90af79c259b811a56f28ee52addb3',
  'Sigma-distill-8B-nfe4': 'a0d7c889d6087e293857748b5a18c7ce37ed2f10',
  'Sigma-distill-8B-nfe8': 'f97bbf6d2d333296241a5587cb03568f6a0e944a',
  'Sigma-distill-8B-nfe16': '46fc66b26da987151c54697630c33d3ff4b8b4f9',
  'Sigma-distill-spec-3B': 'a940bf298d9e3a9674b418a73a14c2447061b5a6',
  'Sigma-distill-spec-8B': '2127d610bf64316807d120420025f1fdd2db78ae',
};
export const SIGMA_DECEMBER_INVENTORY = Object.freeze(SIGMA_CHECKPOINT_INVENTORY.map(
  ({ shortName, repoId, scale, nativeNfe }) => Object.freeze({
    repoId, scale, pinnedCommitSha: DECEMBER_PINS[shortName],
    nativeNfe: shortName.includes('-nfe') ? nativeNfe : null,
    samplingBounds: shortName.includes('-nfe') ? Object.freeze([-3, 6] as const) : null,
  }),
));

export const SIGMA_POLICY_HF_DECEMBER: SigmaExecutionPolicy = Object.freeze({
  ...SIGMA_POLICY_HF_SHIPPED,
  hfRevision: 'december',
  nativeNfe: 2,
  modeCSchedule: 'III-A',
});

/** Fresh-x0 generation only. Neither speculative draft nor Mode D calls this. */
export function resolveSigmaDmdSampling(
  scale: SigmaModelScale, policy: SigmaExecutionPolicy, learned: readonly [number, number],
  phases?: number, bounds?: readonly [number, number],
) {
  const selected = policy.hfRevision === 'december'
    ? SIGMA_DECEMBER_INVENTORY.find(c => c.scale === scale && c.nativeNfe === (policy.nativeNfe ?? 2))
    : undefined;
  if (policy.hfRevision === 'december' && (!selected || (phases != null && phases !== selected.nativeNfe))) {
    throw new RangeError('Use the selected December checkpoint native NFE.');
  }
  return {
    phases: phases ?? selected?.nativeNfe ?? 2,
    bounds: bounds ?? selected?.samplingBounds ?? learned,
  };
}
