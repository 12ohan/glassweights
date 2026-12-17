/**
 * Shared Headless TypeScript Contracts for NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`src/sigma/types.ts`)
 *
 * Frozen SIGMA1 Step-0 contracts enabling strictly disjoint parallel implementation across:
 *   - Slice 1A: `spec.ts`, `ledger.ts`, `prng.ts`, `parameters.ts`, `index.ts`
 *   - Slice 1B: `schedule.ts`, `rope.ts`, `attention.ts`, `readout.ts`, `steering.ts`
 *   - Slice 1C: `forward.ts`, `modeC.ts`, `modeD.ts`
 *   - SIGMA2+:  `fixtures.ts`, `archReadouts.ts`, `session.ts`, `scene/*`, `app/*`, `story/*`
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (arXiv:2610.02665v2 + 14-repo HF census).
 * Locked Decisions (`C-1`–`C-7`) & Director Addendum Guards (#1–#8):
 *   - `C-1` Single full-depth miniature `FullDepth-Narrow`:
 *       C1 (3B analog): 26L, d=24, d_q=32, d_kv=8, H_q=8, H_kv=2, d_h=4, d_ff=72, d_e=16, d_sin=64, V=256, L'=8, r=2, P_B=32
 *       C2 (8B analog): 34L, d=32, d_q=32, d_kv=8, H_q=8, H_kv=2, d_h=4, d_ff=112, d_e=16, d_sin=64, V=256, L'=8, r=2, P_B=32
 *       Visualization horizon `T_max_viz = 128`, cooperative `4L` layer chunks (`<= 8 ms`/slice).
 *   - `C-2` Paper-Optimal default execution policy with explicit 1-click HF-Shipped toggles.
 *   - `C-3` Mode D default `kappa_fb = 2`, `L_cand = 8`, Welford SE strictly badged `i.i.d. diagnostic approximation`.
 *   - `C-4` Exact HF `provenance.json` MS-SUSReg schedule endpoints for 3B / 8B + unreg & HF Bug-A presets.
 *   - `C-5` Parameterized `b_hist in {1, 2, 4} B` (default `2 B`) and `< 1e-6` U-repair mean toggle.
 *
 * 100% clean-room original TypeScript — zero DOM, WebGL, Node built-ins, ambient RNG, or sibling imports.
 */

// ============================================================================
// CORE SCALAR UNIONS & PROVENANCE TAGS
// ============================================================================

/** Dual backbone scale selector: `'3b'` (`C1`, 26L) vs. `'8b'` (`C2`, 34L). */
export type SigmaModelScale = '3b' | '8b';

/** Five unified execution modes on the single weight-tied Sigma backbone. */
export type SigmaMode = 'A' | 'A_prime' | 'B' | 'C' | 'D';

/** Active stream / CFG branch role: Clean AR (`R`), Conditional Diffusion (`C`), Unconditional (`U`). */
export type SigmaStreamBranch = 'R' | 'C' | 'U';

/** Strict trajectory provenance distinguishing the exact miniature backbone from the quarantined `A-77` analytic denoiser. */
export type SigmaTrajectorySource = 'ExactMiniature' | 'AnalyticPosterior';

/** 5-tier epistemic provenance rubric (Audit §1.3). */
export type SigmaEpistemicTag =
  | 'VERIFIED-CANONICAL'
  | 'DERIVED'
  | 'IMPL-SPECIFIC'
  | 'SECONDARY'
  | 'UNRESOLVED-DISCREPANCY';

/** Four verified structural checkpoint classes across the 14 official HF repos (Audit §3.3). */
export type SigmaCheckpointClass = '3B-2VD' | '8B-2VD' | '3B-3VD' | '8B-3VD';

/** Identifiers for independently verified HF release packaging bugs (`S17–S23`). */
export type SigmaHfBugId = 'BugA' | 'BugB' | 'BugC' | 'BugD' | 'BugE' | 'BugF' | 'BugG';

/** Parameterized persistent KV byte width `b_hist` (`C-5`, `S24`). */
export type SigmaKvHistBytes = 1 | 2 | 4;

/** Direction estimator for `< 1e-6` U-repair (`C-5`, `S29`). */
export type SigmaRepairMeanKind = 'arithmetic' | 'spherical';

// ============================================================================
// FROZEN 9-AXIS EXECUTION COORDINATE SYSTEM (AUDIT §5.5)
// ============================================================================

/**
 * Immutable 9-axis execution coordinate indexing every Sigma trace tensor, pick hit,
 * chart datum, and invariant assertion (`SIGMA0_ARCHITECTURE_AUDIT.md` §5.5).
 *
 * Construct exclusively via `createExecutionCoord()` in `src/sigma/spec.ts` so every
 * instance is validated and `Object.freeze()`-immutable.
 */
export interface SigmaExecutionCoord {
  /** (1) Config `C1` (`'3b'`, 26L) or `C2` (`'8b'`, 34L). */
  readonly modelScale: SigmaModelScale;
  /** (1b) Deterministic SHA-256 weight-identity digest. */
  readonly weightHash: string;
  /** (2) Execution mode (`A` | `A_prime` | `B` | `C` | `D`). */
  readonly mode: SigmaMode;
  /** (3) Block window or Mode C round index (`>= 0`). */
  readonly windowIndex: number;
  /** (4) Denoising step or Mode D MC draw index (`>= 0`). */
  readonly stepIndex: number;
  /** (4b) Exact FP64 log-NSR `gamma(t)` at this step. */
  readonly gamma: number;
  /** (5) Clean AR (`R`) | Conditional Diffusion (`C`) | Unconditional (`U`). */
  readonly streamBranch: SigmaStreamBranch;
  /** (6) `T_curr`: logical committed token length (`>= 0`). */
  readonly committedLen: number;
  /** (6b) `T_hist = T_curr - k_pend` (`k_pend in {0, 1}`): materialized KV slots. */
  readonly kvMaterializedLen: number;
  /** (7) Physical layer index `0..N_L` (`0` = L0 front-end, `1..N_L` = physical transformer layers). */
  readonly layerIndex: number;
  /** (7b) Active slot index `i in {0..L'-1}` or `0..L_cand-1`. */
  readonly slotIndex: number;
  /** (8) Immutable CoW session / branch identifier. */
  readonly branchId: string;
  /** (9) Strict fixture provenance (`ExactMiniature` | `AnalyticPosterior`). */
  readonly trajectorySource: SigmaTrajectorySource;
}

// ============================================================================
// PRODUCTION, MINIATURE, CHECKPOINT & DISCLOSURE CONFIG INTERFACES
// ============================================================================

export type SigmaSchedulePresetId =
  | 'ms_susreg_3b'
  | 'ms_susreg_8b'
  | 'sigma_unreg_3b'
  | 'hf_bug_a_fallback';

export interface SigmaSchedulePreset {
  readonly id: SigmaSchedulePresetId;
  readonly label: string;
  /** Exact FP64 lower endpoint `gamma_0`. */
  readonly gammaMin: number;
  /** Exact FP64 upper endpoint `gamma_1`. */
  readonly gammaMax: number;
  /** Tuple `[gamma_0, gamma_1]`. */
  readonly gammaBounds: readonly [number, number];
  /** Exact FP64 `sigma_0 = sqrt(sigmoid(gamma_0)) > 0` (finite minimum noise at `t = 0`). */
  readonly sigma0: number;
  /** Exact FP64 `alpha_0 = sqrt(sigmoid(-gamma_0))`. */
  readonly alpha0: number;
  /** Exact FP64 `sigma_1 = sqrt(sigmoid(gamma_1))`. */
  readonly sigma1: number;
  /** Exact FP64 `alpha_1 = sqrt(sigmoid(-gamma_1))`. */
  readonly alpha1: number;
  readonly provenance: string;
  readonly tag: SigmaEpistemicTag;
  readonly isBugFallback: boolean;
}

export interface SigmaProductionConfig {
  readonly scale: SigmaModelScale;
  readonly configId: 'C1' | 'C2';
  readonly modelName: string;
  readonly modelType: 'nemotron_labs_sigma';
  readonly architectureName: 'NemotronLabsSigmaModel';
  readonly backboneFamily: string;
  readonly numHiddenLayers: 26 | 34;
  readonly hiddenSize: 3072 | 4096;
  readonly intermediateSize: 9216 | 14336;
  readonly numAttentionHeads: 32;
  readonly numKeyValueHeads: 8;
  readonly kvGroupSize: 4;
  readonly headDim: 128;
  readonly qProjOutDim: 4096;
  readonly kvProjOutDim: 1024;
  readonly vocabSize: 131072;
  readonly latentDim: 16;
  readonly sinusoidalDim: 64;
  readonly sinusoidalFreqCount: 32;
  readonly blockSize: 32;
  readonly bernsteinDegree: 32;
  readonly drafterLoraRank: 128;
  readonly rmsNormEps: 1e-5;
  readonly embeddingNormEps: 1e-8;
  readonly ropeTheta: 1_000_000;
  readonly originalMaxPositionEmbeddings: 16384;
  readonly baseMaxPositionEmbeddings: 4096;
  readonly instructMaxPositionEmbeddings: 8192;
  readonly yarnNominalFactor: 16.0;
  readonly yarnEffectiveFactorBase: 0.25;
  readonly yarnEffectiveFactorInstruct: 0.5;
  readonly yarnBetaFast: 32.0;
  readonly yarnBetaSlow: 1.0;
  readonly yarnMscale: 1.0;
  readonly yarnMscaleAllDim: 1.0;
  readonly llama4ScalingBeta: 0.1;
  readonly tieWordEmbeddings: false;
  readonly bias: false;
  readonly adaLnLayers: 0;
  readonly defaultDisableOutputPrior: false;
  readonly bosTokenId: 1;
  readonly eosTokenIdBase: 2;
  readonly eosTokenIdInstruct: 11;
  readonly padTokenId: 0;
  readonly modeDKDiff: 128;
  readonly modeDKRec: 8;
  /** Exact parameter counts reconciled against all 42/42 HF safetensors headers (`0 B` diff). */
  readonly backboneParams: number;
  readonly singleVocabMatrixParams: number;
  readonly auxF32Params: number;
  readonly auxBf16Params: number;
  readonly auxTotalParams: number;
  readonly totalParams2VD: number;
  readonly totalParams3VD: number;
  readonly headlineParams2VDExclAux: number;
  readonly structuralParams3VDExclAux: number;
  readonly drafterLoraParams: number;
  readonly drafterHeadParams: number;
  readonly drafterTotalParams: number;
  /** Derived roofline & geometry invariants (`Audit §5.2, §6.3, §10.3`). */
  readonly kvToLatentElementRatio: 3328 | 4352;
  readonly backboneFlopCoeffCbb: number;
  readonly tCrossBackboneOnly: 14208 | 26624;
  readonly tCrossFullDenseHead: number;
  readonly tCrossPackedM3: number;
  readonly layerNlDeadDenseFraction: number;
  readonly defaultSchedulePresetId: SigmaSchedulePresetId;
  readonly defaultGammaBounds: readonly [number, number];
  readonly weightLicense: 'nvidia-nemotron-open-model-license';
}

export interface SigmaMiniConfig {
  readonly scale: SigmaModelScale;
  readonly configId: 'C1' | 'C2';
  readonly profileName: 'FullDepth-Narrow';
  readonly numHiddenLayers: 26 | 34;
  readonly hiddenSize: 24 | 32;
  readonly intermediateSize: 72 | 112;
  readonly numAttentionHeads: 8;
  readonly numKeyValueHeads: 2;
  readonly kvGroupSize: 4;
  readonly headDim: 4;
  readonly rotaryPlanes: 2;
  readonly qProjOutDim: 32;
  readonly kvProjOutDim: 8;
  readonly vocabSize: 256;
  readonly latentDim: 16;
  readonly sinusoidalDim: 64;
  readonly sinusoidalFreqCount: 32;
  readonly blockSize: 8;
  readonly drafterLoraRank: 2;
  readonly bernsteinDegree: 32;
  readonly legacyMlpHiddenDim: 1024;
  /** Locked visualization horizon `T_max_viz = 128` (headroom up to `256`). */
  readonly maxVizContextLen: 128;
  readonly maxHeadroomContextLen: 256;
  /** Resumable cooperative layer chunk boundary (`4L`, `<= 8 ms`/slice even @ 4x CI). */
  readonly cooperativeChunkLayers: 4;
  readonly cooperativeSliceBudgetMs: 8;
  readonly rmsNormEps: 1e-5;
  readonly embeddingNormEps: 1e-8;
  readonly ropeTheta: 1_000_000;
  readonly originalMaxPositionEmbeddings: 16384;
  readonly maxPositionEmbeddings: 4096;
  readonly yarnNominalFactor: 16.0;
  readonly yarnEffectiveFactor: 0.25;
  readonly yarnBetaFast: 32.0;
  readonly yarnBetaSlow: 1.0;
  readonly yarnMscale: 1.0;
  readonly yarnMscaleAllDim: 1.0;
  readonly llama4ScalingBeta: 0.1;
  readonly tieWordEmbeddings: false;
  readonly bias: false;
  readonly adaLnLayers: 0;
  /** Tile size `B_V = 64` for `A-10` online tiled streaming readout. */
  readonly vocabTileSize: 64;
  readonly modeDKDiff: 128;
  readonly modeDKRec: 8;
  readonly defaultModeDCandidateLen: 8;
  readonly supportedModeDCandidateLens: readonly [8, 16, 32];
  readonly bosTokenId: 1;
  readonly eosTokenId: 2;
  readonly padTokenId: 0;
  readonly imStartTokenId: 10;
  readonly imEndTokenId: 11;
  readonly defaultSeed: number;
  readonly defaultSchedulePresetId: SigmaSchedulePresetId;
  readonly defaultGammaBounds: readonly [number, number];
}

export interface SigmaCheckpointEntry {
  /** Collection ordinal `1..14`. */
  readonly index: number;
  readonly repoId: string;
  readonly shortName: string;
  readonly pinnedCommitSha: string;
  readonly scale: SigmaModelScale;
  readonly structuralClass: SigmaCheckpointClass;
  readonly shards: 2 | 4;
  readonly tensorCount: 243 | 315 | 244 | 316;
  readonly exactParams: number;
  readonly payloadBytes: number;
  readonly totalFileBytes: number;
  readonly maxPositionEmbeddings: 4096 | 8192;
  /** `null` when omitted in `config.json` (triggering Bug A fallback to `"legacy"`). */
  readonly configScheduleParam: 'projected_bernstein' | null;
  readonly onDiskHasBernsteinTensors: true;
  readonly includeArHead: boolean;
  readonly nativeFamily: 'phased_dmd' | null;
  readonly nativeNfe: 2 | 4 | 8 | 16 | null;
  readonly configEosTokenId: 2;
  readonly generationConfigEosTokenId: 2 | 11;
  readonly tokenizerEosToken: '</s>' | '<|im_end|>';
  readonly configSelfCond: boolean;
  readonly generationSelfCond: 'on' | 'off';
  readonly bugs: readonly SigmaHfBugId[];
  readonly license: 'nvidia-nemotron-open-model-license';
  readonly gated: false;
  readonly notes: string;
}

export interface SigmaEqualNumberMeaning {
  readonly symbol: string;
  readonly label: string;
  readonly context: string;
  readonly citation: string;
}

export interface SigmaEqualNumberEntry {
  readonly value: 32 | 128 | 4096 | 8;
  readonly formattedValue: string;
  readonly meanings: readonly SigmaEqualNumberMeaning[];
  readonly disambiguationWarning: string;
}

export interface SigmaPrecisionStratigraphyRow {
  readonly id: string;
  readonly operatorGroup: string;
  readonly paperMsSusReg: string;
  readonly paperUnregPreg: string;
  readonly hfSafetensorsAndModeling: string;
  readonly tag: SigmaEpistemicTag;
  readonly divergenceNote: string;
  readonly citation: string;
}

export interface SigmaDualScaleRatioRow {
  readonly id: string;
  readonly label: string;
  readonly formula: string;
  readonly prod3b: string;
  readonly prod8b: string;
  readonly miniC1: string;
  readonly miniC2: string;
  readonly prod3bNumeric: number;
  readonly prod8bNumeric: number;
  readonly miniC1Numeric: number;
  readonly miniC2Numeric: number;
  readonly denominatorNote: string;
  readonly disclosureNote: string;
}

// ============================================================================
// DISCREPANCY, PAPER-VS-HF & OPEN-SWITCH LEDGER (`S1–S30`, AUDIT §8)
// ============================================================================

export type SigmaLedgerId =
  | 'S1'  | 'S2'  | 'S3'  | 'S4'  | 'S5'  | 'S6'  | 'S7'  | 'S8'  | 'S9'  | 'S10'
  | 'S11' | 'S12' | 'S13' | 'S14' | 'S15' | 'S16' | 'S17' | 'S18' | 'S19' | 'S20'
  | 'S21' | 'S22' | 'S23' | 'S24' | 'S25' | 'S26' | 'S27' | 'S28' | 'S29' | 'S30';

export type SigmaLedgerGroup =
  | 'resolved_unspecified'
  | 'paper_vs_hf_divergence'
  | 'hf_release_bug'
  | 'open_switch_errata';

export interface SigmaLedgerEntry {
  readonly id: SigmaLedgerId;
  readonly group: SigmaLedgerGroup;
  readonly title: string;
  readonly tag: SigmaEpistemicTag;
  readonly paperBehavior: string;
  readonly hfBehavior: string;
  readonly texCitation: string;
  readonly hfCitation: string;
  readonly uiBadge: string;
  readonly impact: string;
}

// ============================================================================
// DETERMINISTIC SEEDED PRNG (`prng.ts` — ZERO AMBIENT RNG)
// ============================================================================

export interface SigmaPrng {
  /** Unsigned 32-bit integer in `[0, 2^32 - 1]`. */
  nextUint32(): number;
  /** Uniform binary64 sample in `[0, 1)`. */
  nextFloat64(): number;
  /** Strictly open uniform sample in `(0, 1)` safe for `Math.log` / Box-Muller. */
  nextOpenUnitFloat64(): number;
  /** Deterministic standard normal sample `N(0, 1)` via Box-Muller transform. */
  nextGaussian(): number;
  /** Fills `out` in-place with i.i.d. `N(0, std^2)` binary64 draws (default `std = 1`). */
  fillGaussianF64(out: Float64Array, std?: number): Float64Array;
  /** Fills `out` in-place with i.i.d. `N(0, std^2)` binary32 draws (default `std = 1`). */
  fillGaussianF32(out: Float32Array, std?: number): Float32Array;
  /** Non-aliasing clone at the exact same internal state. */
  clone(): SigmaPrng;
  /** Snapshot of the internal 32-bit PRNG state word. */
  getState(): number;
}

// ============================================================================
// PARAMETER CONTAINERS (`parameters.ts` — CO-RESIDENT C1 + C2)
// ============================================================================

export interface SigmaLayerWeights {
  /** 1-indexed physical transformer layer (`1..N_L`). */
  readonly layerIndex: number;
  /** Pre-Attention RMSNorm scale `[d]`. */
  readonly norm1: Float32Array;
  /** Pre-FFN RMSNorm scale `[d]`. */
  readonly norm2: Float32Array;
  /** Query projection `W_Q`: `[d_q, d]`, bias-free. */
  readonly wQ: Float32Array;
  /** Key projection `W_K`: `[d_kv, d]`, bias-free. */
  readonly wK: Float32Array;
  /** Value projection `W_V`: `[d_kv, d]`, bias-free. */
  readonly wV: Float32Array;
  /** Output projection `W_O`: `[d, d_q]`, bias-free. */
  readonly wO: Float32Array;
  /** SwiGLU gate projection `W_gate`: `[d_ff, d]`, bias-free. */
  readonly wGate: Float32Array;
  /** SwiGLU up projection `W_up`: `[d_ff, d]`, bias-free. */
  readonly wUp: Float32Array;
  /** SwiGLU down projection `W_down`: `[d, d_ff]`, bias-free. */
  readonly wDown: Float32Array;
}

export interface SigmaDrafterLayerLora {
  /** 1-indexed physical transformer layer (`1..N_L`). */
  readonly layerIndex: number;
  /** Pass-1-only Q LoRA down projection `[r, d]`. */
  readonly loraQ_A: Float32Array;
  /** Pass-1-only Q LoRA up projection `[d_q, r]`. */
  readonly loraQ_B: Float32Array;
  /** Pass-1-only V LoRA down projection `[r, d]`. */
  readonly loraV_A: Float32Array;
  /** Pass-1-only V LoRA up projection `[d_kv, r]`. */
  readonly loraV_B: Float32Array;
}

/**
 * Paper-specified Mode C trained drafter parameterization (`arxiv.tex:4757`):
 * Pass-1-only `Q,V` LoRA (`r = 2` mini / `128` prod) + dedicated `W_out,2^draft` head.
 * Strictly disabled on Pass-2 verify and on Schedule `III-A` Pass-1 Row 0!
 */
export interface SigmaDrafterAdapter {
  readonly rank: number;
  readonly alphaScale: number;
  /** `N_L` entries indexed `0..N_L-1` corresponding to physical layers `1..N_L`. */
  readonly layers: readonly SigmaDrafterLayerLora[];
  /** Dedicated draft readout head `W_out,2^draft`: `[V, d]`. */
  readonly wOut2Draft: Float32Array;
}

/**
 * Variant A Legacy `NLCDNoiseSchedule` monotonic 1024-MLP weights (`modeling:291–314`).
 *
 * Canonical 3-tensor (`3,072` scalars for `hiddenDim = 1024`) parameterization:
 *   w1 = softplus(W1),  w2 = 0.01 * softplus(W2)
 *   g(x) = sum_{j=0}^{H-1} w2_j * tanh(w1_j * (x - 0.5) + b1_j)
 *   gamma_tilde(t) = (g(t) - g(0)) / (g(1) - g(0)) in [0, 1]
 *   d(gamma_tilde)/dt = g'(t) / (g(1) - g(0)),
 *     g'(t) = sum_{j=0}^{H-1} w2_j * w1_j * sech^2(w1_j * (t - 0.5) + b1_j).
 */
export interface SigmaLegacyMlpWeights {
  readonly hiddenDim: number;
  /** Raw unconstrained input weights `W1`: `[hiddenDim]` (`FP64`), transformed via `softplus(W1)`. */
  readonly w1: Float64Array;
  /** Hidden biases `b1`: `[hiddenDim]` (`FP64`). */
  readonly b1: Float64Array;
  /** Raw unconstrained output weights `W2`: `[hiddenDim]` (`FP64`), transformed via `0.01 * softplus(W2)`. */
  readonly w2: Float64Array;
}

export interface SigmaCanonicalWeightTensor {
  readonly name: string;
  readonly dtype: 'float32' | 'float64';
  readonly shape: readonly number[];
  readonly data: Float32Array | Float64Array;
}

export interface SigmaWeights {
  readonly scale: SigmaModelScale;
  readonly config: SigmaMiniConfig;
  readonly seed: number;
  /** Deterministic SHA-256 hex digest over all canonical weight tensors. */
  readonly weightHash: string;
  /** Stream-1 clean token embeddings `U` (`encoder.embed_tokens.weight`): `[V, d]`. */
  readonly embedTokens: Float32Array;
  /** Stream-2 untied diffusion readout head `P_z` (`diffusion_head.weight`): `[V, d]`. */
  readonly diffusionHead: Float32Array;
  /** Stream-1 untied AR head `P_c` (`ar_head.weight`): `[V, d]`. */
  readonly arHead: Float32Array;
  /** Terminal RMSNorm (`encoder.norm.weight`): `[d]`. */
  readonly finalNorm: Float32Array;
  /** Physical transformer layers `1..N_L` (`length === config.numHiddenLayers`). */
  readonly layers: readonly SigmaLayerWeights[];
  /** Raw unnormalized continuous embedding matrix `M` (`replaid_embedding_matrix.matrix`): `[V, d_e]`. */
  readonly eRaw: Float32Array;
  /** Unit-sphere normalized anchors `E_tilde_v = M_v / (||M_v||_2 + 1e-8) in S^{15}`: `[V, d_e]`. */
  readonly eTilde: Float32Array;
  /** Layer-0 noisy latent projection `A_z` (`replaid_input_linear.weight`): `[d, d_e]`, bias-free. */
  readonly aZ: Float32Array;
  /** Layer-0 self-conditioning projection `A_c` (`replaid_selfcond_linear.weight`): `[d, d_e]`, bias-free. */
  readonly aC: Float32Array;
  /** Layer-0 64D sinusoidal time projection `A_t` (`replaid_gamma_linear.weight`): `[d, d_sin]`, bias-free. */
  readonly aT: Float32Array;
  /** Simplex Bernstein increments `psi_i >= 1e-3/32`, `sum psi_i = 1`: `[P_B]` (`Float64Array`). */
  readonly bernsteinIncrements: Float64Array;
  /** Learned `FP64` log-NSR endpoints `[gamma_0, gamma_1]`. */
  readonly gammaBounds: readonly [number, number];
  /** Variant A legacy 1024-MLP schedule weights. */
  readonly legacyMlp: SigmaLegacyMlpWeights;
  /** Mode C Paper-only trained drafter adapter (Pass-1 `Q,V` LoRA + `W_out,2^draft`). */
  readonly drafter: SigmaDrafterAdapter;
}

/** Zero-reallocation co-resident C1 (3B, 26L) and C2 (8B, 34L) miniature weights (`6.04 MiB` total session). */
export interface SigmaCoResidentWeights {
  readonly c1: SigmaWeights;
  readonly c2: SigmaWeights;
}

// ============================================================================
// SCHEDULE, TIME GRID & SAMPLER TYPES (`schedule.ts`, AUDIT §4.5)
// ============================================================================

export type SigmaScheduleKind = 'projected_bernstein' | 'legacy_mlp';
export type SigmaTimeGridKind = 'G1_uniform_t' | 'G2_uniform_gamma' | 'G3_edm_sigma';
export type SigmaSamplerKind = 'U1_ddpm' | 'U2_ddim' | 'U3_phased_dmd';
export type SigmaDmdVariant = 'paper_alg3_M' | 'hf_generate_M_plus_1';

export interface SigmaScheduleEval {
  /** Normalized diffusion time `t in [0, 1]`. */
  readonly t: number;
  /** Normalized monotonic schedule output `gamma_tilde(t) in [0, 1]`. */
  readonly gammaTilde: number;
  /** Exact `FP64` derivative `d(gamma_tilde)/dt > 0`. */
  readonly dGammaTildeDt: number;
  /** Log-NSR `gamma(t) = gamma_0 + (gamma_1 - gamma_0) * gamma_tilde(t)`. */
  readonly gamma: number;
  /** Exact `FP64` derivative `d(gamma)/dt = (gamma_1 - gamma_0) * dGammaTildeDt > 0`. */
  readonly dGammaDt: number;
  /** Signal scale `alpha_t = sqrt(sigmoid(-gamma(t)))`. */
  readonly alpha: number;
  /** Signal variance `alpha_t^2 = sigmoid(-gamma(t))`. */
  readonly alphaSq: number;
  /** Direct noise scale `sigma_t = sqrt(sigmoid(gamma(t)))` (NEVER `sqrt(1 - alpha_t^2)`). */
  readonly sigma: number;
  /** Direct noise variance `sigma_t^2 = sigmoid(gamma(t))`. */
  readonly sigmaSq: number;
  /** Signal-to-noise ratio `SNR(t) = exp(-gamma(t))`. */
  readonly snr: number;
  /** Exact `d(SNR)/dt = -dGammaDt * exp(-gamma(t)) < 0` (EXCLUSIVELY consumed by Mode D!). */
  readonly snrPrime: number;
  /** Layer-0 variance denominator `v_z = alpha_t^2 / d_e + sigma_t^2`. */
  readonly zVar: number;
}

export interface SigmaSignFlipStatus {
  readonly sampler: SigmaSamplerKind;
  /** `gamma_s - gamma_t < 0` for reverse step `s < t`. */
  readonly deltaGamma: number;
  /** Score temperature `tau in (0, 1]`. */
  readonly scoreTemp: number;
  /** Exact sign-flip threshold (`kappa = -expm1(dGamma)` for U1; `eta = -expm1(dGamma/2)` for U2; `1.0` for U3). */
  readonly thresholdTau: number;
  /** Coefficient `c_z = (1 - threshold / tau) * (alpha_s / alpha_t)` on `z_t` (`0` for U3). */
  readonly coeffZ: number;
  /** Coefficient `c_e = (threshold / tau) * alpha_s` on `e_hat` (`alpha_s` for U3). */
  readonly coeffE: number;
  /** Stochastic noise std (`sigma_s * sqrt(kappa)` for U1; `0` for U2; `sigma_s` for U3). */
  readonly noiseStd: number;
  /** True iff `coeffZ < 0` (`tau < kappa` for U1, `tau < eta` for U2, `false` for U3). */
  readonly isSignFlipped: boolean;
}

export interface SigmaSamplerStepResult {
  readonly sampler: SigmaSamplerKind;
  readonly gammaT: number;
  readonly gammaS: number;
  /** Next carried `FP64` noisy state `z_s`: `[seqLen, latentDim]`. */
  readonly zNext: Float64Array;
  readonly signFlip: SigmaSignFlipStatus;
  readonly seqLen: number;
  readonly latentDim: number;
}

// ============================================================================
// DEEPSEEK-V3 YARN ROPE & LLAMA-4 SCALING TYPES (`rope.ts`, AUDIT §5.4, §8.1)
// ============================================================================

export interface SigmaYarnConfig {
  /** Canonical RoPE base `Theta = 1_000_000` (zero `500000` in TeX/HF). */
  readonly ropeTheta: number;
  readonly headDim: number;
  readonly maxPositionEmbeddings: number;
  readonly originalMaxPositionEmbeddings: number;
  /** Nominal `rope_scaling.factor` (`16.0`) passed to `mscale` (`S6`). */
  readonly nominalFactor: number;
  /** Effective YaRN ramp factor `maxPos / origMax` (`0.25` base, `0.50` instruct; `S6`). */
  readonly effectiveFactor: number;
  readonly betaFast: number;
  readonly betaSlow: number;
  readonly mscale: number;
  readonly mscaleAllDim: number;
  /** Llama-4 query temperature scaling coefficient `beta = 0.1` (`1 + 0.1 * log(1 + floor(p / 16384))`). */
  readonly llama4ScalingBeta: number;
}

export interface SigmaRopeTables {
  readonly config: SigmaYarnConfig;
  readonly maxLen: number;
  readonly halfDim: number;
  /** Per-plane inverse frequencies `[halfDim]` (`FP64`). */
  readonly invFreq: Float64Array;
  /** Precomputed `cos(p * invFreq_i) * attentionScaling`: `[maxLen, halfDim]`. */
  readonly cos: Float32Array;
  /** Precomputed `sin(p * invFreq_i) * attentionScaling`: `[maxLen, halfDim]`. */
  readonly sin: Float32Array;
  readonly attentionScaling: number;
}

export interface SigmaBf16SnapProbe {
  readonly position: number;
  readonly snappedPosition: number;
  readonly planeIndex: number;
  readonly invFreq: number;
  readonly exactAngleRad: number;
  readonly snappedAngleRad: number;
  readonly deltaAngleRad: number;
  readonly deltaAngleDeg: number;
  readonly exactCos: number;
  readonly snappedCos: number;
  readonly exactSin: number;
  readonly snappedSin: number;
}

// ============================================================================
// 16D HYPERSPHERE GEOMETRY & AFFINE STEERING TYPES (`steering.ts`, AUDIT §4.1, §4.4)
// ============================================================================

export type SigmaBasisMode = 'trajectory' | 'steering' | 'vocab_svd';

/** Effective numerical rank of `B = [u, v] in R^{16 x 2}` (Director Addendum Guard #5). */
export type SigmaSteeringRank = 0 | 1 | 2;

export interface SigmaProjectionBasis3D {
  readonly mode: SigmaBasisMode;
  readonly dim: number;
  /** Three strictly orthonormal `FP64` columns (`length === dim === 16`). */
  readonly q1: Float64Array;
  readonly q2: Float64Array;
  readonly q3: Float64Array;
  /** Rank of source vectors before deterministic orthonormal completion (`0 | 1 | 2 | 3`). */
  readonly inputRank: 0 | 1 | 2 | 3;
  /** True when silently locked during active pointer drags. */
  readonly locked: boolean;
  /** Isotropic 16D reference energy `3 / 16 = 0.1875` (NEVER hardcode `81.25%` loss on selected vectors!). */
  readonly isotropicEnergyRef: number;
  /** Isotropic RMS projected radius `sqrt(3 / 16) = 0.4330127...` (NEVER label as arithmetic expected radius!). */
  readonly rmsProjectedRadius: number;
}

export interface SigmaSteeringConeGeometry {
  /** Base unsteered expectation `e_c in B^16`: `[16]` (`FP64`). */
  readonly eCond: Float64Array;
  /** Unconditional expectation `e_u in B^16`: `[16]` (`FP64`). */
  readonly eUncond: Float64Array;
  /** Scaled noisy state `z_t / alpha_t in R^16`: `[16]` (`FP64`). */
  readonly zOverAlpha: Float64Array;
  /** CFG ray `u = e_c - e_u`: `[16]` (`FP64`). */
  readonly rayU: Float64Array;
  /** Score-temperature ray `v = e_c - z_t / alpha_t`: `[16]` (`FP64`). */
  readonly rayV: Float64Array;
  /** Current affine-steered target `e_hat(w, tau)`: `[16]` (`FP64`). */
  readonly eHat: Float64Array;
  readonly guidanceScale: number;
  readonly scoreTemp: number;
  /** Non-negative cone coordinates `lambda_u = (w - 1) / tau`, `lambda_v = 1 / tau - 1`. */
  readonly lambdaU: number;
  readonly lambdaV: number;
  readonly normECond: number;
  readonly normEHat: number;
  readonly normU: number;
  readonly normV: number;
  /** True iff `||e_hat||_2 > 1.0` (cone escapes `B^16`). */
  readonly escapesUnitBall: boolean;
  /** Exact sphere exit parameter `s_max(d)` along current steering ray (`null` when `d = 0`). */
  readonly sphereExitParam: number | null;
  /** Singular values `sigma_1 >= sigma_2 >= 0` of `B = [u, v]`. */
  readonly singularValues: readonly [number, number];
  /** Condition number `kappa_2(B) = sigma_1 / sigma_2` (`null` if `rank < 2`; never formatted as literal `Infinity`). */
  readonly conditionNumber: number | null;
  readonly sinThetaUV: number;
  readonly rank: SigmaSteeringRank;
  /** True iff `rank === 2`, `||u||, ||v|| > 1e-6`, `|sin(theta_uv)| > 1e-3`, and `kappa_2(B) < 1e3`. */
  readonly isInvertible2D: boolean;
  readonly rankStatusBadge: string;
}

export interface SigmaCoplanarDisk2D {
  readonly rank: SigmaSteeringRank;
  readonly isInvertible2D: boolean;
  /** Orthonormal plane basis vectors `q1`, `q2` (`[16]`, `FP64`); `q2` zeroed if `rank < 2`. */
  readonly basisQ1: Float64Array;
  readonly basisQ2: Float64Array;
  /** Perpendicular affine offset `c_perp = e_c - Q_2 (Q_2^T e_c)` (`[16]`, `FP64`). */
  readonly cPerp: Float64Array;
  /** Perpendicular distance `d_perp = ||c_perp||_2 in [0, 1]`. */
  readonly dPerp: number;
  /** Exact 2D section disk radius `r_sec = sqrt(max(0, 1 - d_perp^2))`. */
  readonly diskRadius: number;
  readonly eCond2D: readonly [number, number];
  readonly eHat2D: readonly [number, number];
  readonly rayU2D: readonly [number, number];
  readonly rayV2D: readonly [number, number];
  readonly clipRadius: number;
  readonly conditionNumber: number | null;
  readonly fallbackNotice: string | null;
}

export interface SigmaSteeringInversionResult {
  readonly valid: boolean;
  readonly rank: SigmaSteeringRank;
  readonly guidanceScale: number;
  readonly scoreTemp: number;
  readonly lambdaU: number;
  readonly lambdaV: number;
  readonly clampedWBoundary: boolean;
  readonly clampedTauBoundary: boolean;
  readonly clampedToUiBounds: boolean;
  readonly eHat: Float64Array;
  readonly residualNorm: number;
  readonly reason: string | null;
}

export interface SigmaA17RowContract {
  readonly id:
    | 'unguided_or_st'
    | 'emb_cfg_with_st'
    | 'prenorm_lcfg'
    | 'prenorm_lt'
    | 'prenorm_lt_with_emb_cfg';
  readonly label: string;
  readonly rowsWithoutScMultiplier: 1 | 2;
  readonly rowsWithScMultiplier: 1 | 2 | 3;
  readonly rowsWithoutSc: number;
  readonly rowsWithSc: number;
  readonly composable: boolean;
  readonly composabilityNote: string;
  readonly citation: string;
}

// ============================================================================
// DUAL-STREAM ATTENTION, MASKS & LAYER-N_L PRUNING (`attention.ts`, AUDIT §5.1–§5.2)
// ============================================================================

export type SigmaMaskKind = 'M1' | 'M2' | 'M3' | 'M3_alt' | 'M4' | 'M5' | 'M_III_A';

export interface SigmaMaskMatrix {
  readonly kind: SigmaMaskKind;
  readonly numQueries: number;
  readonly numKeys: number;
  readonly cachedPrefixLen: number;
  /** Row-major binary allow mask `[numQueries * numKeys]`: `1` = allowed, `0` = masked (`G in {0.0, 1.0}`). */
  readonly allow: Uint8Array;
  readonly queryRoles: readonly SigmaStreamBranch[];
  readonly keyRoles: readonly SigmaStreamBranch[];
  /** Exact count of allowed `(query, key)` attention pairs `Pi_M`. */
  readonly allowedPairs: number;
  /** True iff unconditional branch `U` has zero attention to cached clean prefix `R` (`1x` prefix conservation). */
  readonly preservesSinglePrefixRead: boolean;
}

export interface SigmaLayerNLOperatorRow {
  /** Operator ordinal `1..10` (Audit §5.2). */
  readonly opIndex: number;
  readonly opName: string;
  readonly statusM4HistoryM1: 'LIVE' | 'DEAD_PRUNABLE';
  readonly statusModeCRow0: 'LIVE' | 'DEAD_PRUNABLE';
  readonly denseCostFormula: string;
  readonly isDenseProjection: boolean;
}

export interface SigmaAttentionStepResult {
  readonly layerIndex: number;
  readonly output: Float32Array;
  readonly keys: Float32Array;
  readonly values: Float32Array;
  readonly inspectedHeadWeights?: Float32Array;
  readonly inspectedHeadIndex?: number;
  readonly allowedPairs: number;
}

// ============================================================================
// NON-COLLAPSIBLE READOUT, OP-LOGITPOST & A-10/A-11/A-12 (`readout.ts`, AUDIT §4.3)
// ============================================================================

export interface SigmaReadoutResult {
  readonly seqLen: number;
  readonly vocabSize: number;
  readonly latentDim: number;
  /** Raw `diffusion_head` logits `h^(N_L) @ P_z^T`: `[seqLen, V]` (`FP32`). */
  readonly headLogits: Float32Array;
  /** `Op-LogitPost` matched-filter logits `(alpha/sigma^2) z_t @ E_tilde^T`: `[seqLen, V]` (`0` when disabled). */
  readonly priorLogits: Float32Array;
  /** Combined posterior logits `headLogits + priorLogits`: `[seqLen, V]`. */
  readonly posteriorLogits: Float32Array;
  /** Softmax probabilities `[seqLen, V]` (empty when `terminalMapBypassed === true`). */
  readonly probs: Float32Array;
  /** Unnormalized expectation `e_c = p @ E_tilde in B^16`: `[seqLen, 16]` (empty when bypassed). */
  readonly expectedEmbed: Float32Array;
  /** Greedy `argmax` token IDs over `posteriorLogits`: `[seqLen]`. */
  readonly argmaxTokenIds: Int32Array;
  readonly maxProbs: Float32Array;
  readonly entropies: Float32Array;
  readonly expectedEmbedNorms: Float32Array;
  readonly outputPriorEnabled: boolean;
  readonly terminalMapBypassed: boolean;
}

export interface SigmaTiledReadoutResult {
  readonly seqLen: number;
  readonly vocabSize: number;
  readonly tileSize: number;
  readonly numTiles: number;
  /** Streamed `e_c = a / Z`: `[seqLen, 16]` (`FP32`, `<= 1 ULP` vs. dense `FP64`-acc). */
  readonly expectedEmbed: Float32Array;
  readonly argmaxTokenIds: Int32Array;
  readonly runningMax: Float64Array;
  readonly runningZ: Float64Array;
  readonly maxAbsErrVsDense?: number;
  readonly maxUlpVsDense?: number;
  readonly peakTileBufferBytes: number;
  readonly denseLogitsBufferBytes: number;
}

export interface SigmaScalingCurvePoint {
  readonly scaleC: number;
  readonly nonlinearEmbed: Float64Array;
  readonly linearRayEmbed: Float64Array;
  readonly nonlinearNorm: number;
  readonly linearRayNorm: number;
  readonly deviationNorm: number;
  readonly linearEscapesBall: boolean;
}

export interface SigmaProgressiveAccumStep {
  readonly rank: number;
  readonly tokenId: number;
  readonly tokenText: string;
  readonly prob: number;
  readonly cumulativeProb: number;
  readonly partialSum: Float64Array;
  readonly partialSumNorm: number;
}

export interface SigmaProgressiveAccumResult {
  readonly slotIndex: number;
  readonly topK: number;
  readonly steps: readonly SigmaProgressiveAccumStep[];
  readonly tailProb: number;
  readonly tailVector: Float64Array;
  readonly tailVectorNorm: number;
  readonly reconstructedEmbed: Float64Array;
  readonly closureError: number;
}

// ============================================================================
// EXECUTION POLICY, KV SLAB, 4L CHUNKING & 5-MODE TRACES (`forward.ts`, `modeC.ts`, `modeD.ts`)
// ============================================================================

/**
 * Explicit toggle contract separating Paper-Optimal (`C-2` default) from Shipped HF
 * `modeling_nemotron_labs_sigma.py` behaviors (`S10–S16`).
 */
export interface SigmaExecutionPolicy {
  readonly hfRevision?: 'november' | 'december' | null;
  /** December Phased DMD checkpoint selection, independent of learned schedule. */
  readonly nativeNfe?: 2 | 4 | 8 | 16;
  /** `true` = packed `M3` (`1x` prefix); `false` = HF sequential 2-pass CFG (`S14`). */
  readonly usePackedM3: boolean;
  /** `true` = fused `M4` commit+denoise; `false` = HF separate `_encode_clean()` (`S14`). */
  readonly useFusedM4: boolean;
  /** `true` = skip Ops 4..10 on Layer `N_L` clean rows (`94.59%/96.15%` dead dense); `false` = HF eager (`S12`). */
  readonly pruneLayerNL: boolean;
  /** `true` = skip `softmax`, `pE`, and `U`-branch on terminal MAP pass; `false` = HF eager (`S13`). */
  readonly terminalMapBypass: boolean;
  /** `'III-A'` (2-call lazy `k_pend=1`) | `'III-B'` (3-call lazy) | `'hf_eager'` (3-call `k_pend=0`) (`S11`). */
  readonly modeCSchedule: 'III-A' | 'III-B' | 'hf_eager';
  /** `'paper_lora'` (Pass-1 `Q,V` LoRA + `W_out,2^draft`) | `'hf_zero_lora'` (`S15`). */
  readonly modeCDrafter: 'paper_lora' | 'hf_zero_lora';
  /** `'paper_alg3_M'` (`M` passes, `sigma(gamma_1)*eps`) | `'hf_generate_M_plus_1'` (`M+1` passes, `randn`) (`S10`). */
  readonly dmdVariant: SigmaDmdVariant;
  /** Canonical `false` (default-ON `FP32` `Op-LogitPost`); `true` ablates output prior (`S5`). */
  readonly disableOutputPrior: boolean;
  /** Mode A' checkpoint self-conditioning flag `I_fb in {0, 1}` (`1` multi-step DMD, `0` 2-phase SpecDec; `S26`). */
  readonly dmdSelfCondFlag: 0 | 1;
}

/**
 * Live Zero-Out Ablation hook (`A-25`, Audit §5.2): zeroes Ops 4..10 outputs on `rowIndices`
 * at 1-indexed physical layer `layerIndex` (`1..N_L`).
 */
export interface SigmaZeroOutPrunedRowMask {
  /** 1-indexed physical transformer layer (`1..N_L`). */
  readonly layerIndex: number;
  /** Active query row indices to zero out after KV write. */
  readonly rowIndices: readonly number[];
}

/** Persistent `O(T)` `B = 1` KV cache slab (zero sliding-window eviction). */
export interface SigmaKvCacheSlab {
  readonly scale: SigmaModelScale;
  readonly weightHash: string;
  readonly numLayers: number;
  readonly kvDim: number;
  readonly capacity: number;
  /** Materialized KV token count `T_hist` (`0..capacity`). */
  materializedLen: number;
  /** Logical committed token count `T_curr = materializedLen + k_pend`. */
  committedLen: number;
  /** Committed discrete token IDs `[capacity]`. */
  readonly tokenIds: Int32Array;
  /** Per-layer key slabs (`N_L` arrays of `[capacity * kvDim]`). */
  readonly keys: readonly Float32Array[];
  /** Per-layer value slabs (`N_L` arrays of `[capacity * kvDim]`). */
  readonly values: readonly Float32Array[];
  /** Absolute RoPE storage positions `[capacity]`. */
  readonly positionIds: Int32Array;
  readonly branchId: string;
}

/** Resumable `4L` layer-chunk execution state for cooperative `<= 8 ms`/slice yielding (Guard #6). */
export interface SigmaLayerChunkState {
  readonly scale: SigmaModelScale;
  readonly numLayers: number;
  /** Next 1-indexed physical layer to run (`1..N_L`, or `N_L + 1` once finished). */
  readonly nextLayerIndex: number;
  readonly hidden: Float32Array;
  readonly numQueries: number;
  readonly hiddenSize: number;
  readonly positionIds: Int32Array;
  readonly mask: SigmaMaskMatrix;
  readonly pendingKeys: readonly (Float32Array | null)[];
  readonly pendingValues: readonly (Float32Array | null)[];
  /** Per-layer residual L2 norms `[N_L + 1]` (`0` = L0 front-end, `1..N_L` = physical layers). */
  readonly layerNorms: Float32Array;
  readonly done: boolean;
  readonly requestGenId: number;
}

/** Monotonic generation token cancelling stale cooperative slices and suppressing stale writes (Guard #6). */
export interface SigmaCancellationToken {
  readonly requestGenId: number;
  isCancelled(): boolean;
}

/** Tier-A `< 1 ms` `A-06` dual-path drag preview (`Op-LogitPost` + Layer-0 variance-rescaled delta). */
export interface SigmaDualPathDragPreview {
  readonly slotIndex: number;
  readonly gamma: number;
  readonly deltaZ: Float64Array;
  readonly perturbedZ: Float64Array;
  readonly layer0ResidualDelta: Float32Array;
  readonly layer0DeltaNorm: number;
  readonly logitPriorDelta: Float32Array;
  readonly previewProbs: Float32Array;
  readonly previewExpectedEmbed: Float32Array;
  readonly previewArgmaxTokenId: number;
  readonly outputPriorEnabled: boolean;
}

/** Retrospective `arxiv.tex:3439` `p >= 0.9` stabilization criterion (Director Addendum Guard #1). */
export interface SigmaStabilizationEntry {
  readonly slotIndex: number;
  readonly terminalTokenId: number;
  readonly terminalTokenText: string;
  readonly terminalProb: number;
  /** Earliest step `k_j^*` staying at `terminalTokenId` with `p >= 0.9` through `t_N`, or `null` if never stabilized. */
  readonly stabilizationStep: number | null;
  /** Ascending lowest-rank tie competition rank (`1, 1, 3, ...`), or `null` if never stabilized. */
  readonly competitionRank: number | null;
  readonly neverStabilized: boolean;
  readonly badge: string;
}

export interface SigmaModeAStepSnapshot {
  readonly stepIndex: number;
  readonly t: number;
  readonly s: number;
  readonly gammaT: number;
  readonly gammaS: number;
  readonly coord: SigmaExecutionCoord;
  readonly zT: Float64Array;
  readonly eFbIn: Float32Array;
  readonly eCond: Float32Array;
  readonly eUncond: Float32Array | null;
  readonly eHat: Float64Array;
  readonly zNext: Float64Array;
  readonly probs: Float32Array;
  readonly argmaxTokenIds: Int32Array;
  readonly maxProbs: Float32Array;
  readonly expectedEmbedNorms: Float32Array;
  readonly signFlip: SigmaSignFlipStatus;
  readonly maskKind: SigmaMaskKind;
  readonly allowedPairs: number;
  readonly contractionRows: number;
}

export interface SigmaModeATrace {
  readonly mode: 'A' | 'A_prime';
  readonly scale: SigmaModelScale;
  readonly weightHash: string;
  readonly windowIndex: number;
  readonly sampler: SigmaSamplerKind;
  readonly timeGrid: SigmaTimeGridKind;
  readonly dmdVariant: SigmaDmdVariant | null;
  readonly blockSize: number;
  readonly commitStride: number;
  readonly committedCount: number;
  readonly guidanceScale: number;
  readonly scoreTemp: number;
  readonly numSteps: number;
  readonly policy: SigmaExecutionPolicy;
  readonly steps: readonly SigmaModeAStepSnapshot[];
  readonly terminalReadout: SigmaReadoutResult;
  readonly committedTokenIds: Int32Array;
  readonly discardedLookaheadTokenIds: Int32Array;
  readonly stabilization: readonly SigmaStabilizationEntry[];
  readonly totalForwardPasses: number;
  readonly nominalNfePerToken: number;
  readonly trueNfePerToken: number;
  readonly trajectorySource: SigmaTrajectorySource;
}

export interface SigmaModeBStepSnapshot {
  readonly stepIndex: number;
  readonly coord: SigmaExecutionCoord;
  readonly inputTokenId: number;
  readonly positionId: number;
  readonly logits: Float32Array;
  readonly probs: Float32Array;
  readonly nextTokenId: number;
  readonly nextTokenProb: number;
  readonly nllNats: number;
  readonly allowedPairs: number;
}

export interface SigmaModeBTrace {
  readonly mode: 'B';
  readonly scale: SigmaModelScale;
  readonly weightHash: string;
  readonly promptLen: number;
  readonly generatedTokenIds: Int32Array;
  readonly steps: readonly SigmaModeBStepSnapshot[];
  readonly totalNllNats: number;
  readonly meanNllNats: number;
}

export interface SigmaModeCScissorResult {
  /** Longest greedy prefix match `a in [0, L']`. */
  readonly acceptedCount: number;
  /** Rejected trailing drafts evicted: `L' - a`. */
  readonly evictedCount: number;
  /** Emitted tokens this round: `a + 1` (`a` drafts + `1` bonus). */
  readonly emittedTokensCount: number;
  /** Exact KV slots retained from Pass-2 verify: strictly `+a` (NEVER `+(a+1)`!). */
  readonly kvRetainedCount: number;
  readonly acceptedTokenIds: Int32Array;
  readonly bonusTokenId: number;
  readonly mismatchSlotIndex: number | null;
  readonly verifyArgmaxIds: Int32Array;
  readonly slotMatched: readonly boolean[];
  readonly acceptanceLength: number;
  readonly tokensPerRound: number;
}

export interface SigmaModeCRoundResult {
  readonly roundIndex: number;
  readonly scale: SigmaModelScale;
  readonly weightHash: string;
  readonly schedule: 'III-A' | 'III-B' | 'hf_eager';
  readonly drafterMode: 'paper_lora' | 'hf_zero_lora';
  readonly blockSize: number;
  readonly committedLenStart: number;
  readonly kvMaterializedStart: number;
  readonly kPendIn: 0 | 1;
  readonly incomingBonusTokenId: number | null;
  readonly kPendOut: 0 | 1;
  readonly draftNoiseZ1: Float64Array;
  readonly draftReadout: SigmaReadoutResult;
  readonly draftTokenIds: Int32Array;
  readonly verifyLogits: Float32Array;
  readonly scissor: SigmaModeCScissorResult;
  readonly forwardCallCount: 2 | 3;
  readonly totalActiveRows: number;
  readonly totalAttentionPairs: number;
  readonly pass1Row0LayerNlLive: boolean;
  readonly committedLenEnd: number;
  readonly kvMaterializedEnd: number;
}

export interface SigmaModeDOptions {
  readonly candidateTokenIds: Int32Array | readonly number[];
  readonly kappaFb?: 1 | 2;
  readonly kDiff?: number;
  readonly kRec?: number;
  readonly seed?: number;
  readonly drawOrderPermutation?: readonly number[];
  readonly numReplicates?: number;
  readonly sliceBudgetMs?: number;
  readonly chunkLayers?: number;
  readonly scheduleKind?: SigmaScheduleKind;
  readonly disableOutputPrior?: boolean;
  readonly cancellation?: SigmaCancellationToken;
  readonly onProgress?: (progress: SigmaModeDProgress) => void;
}

export interface SigmaModeDProgress {
  readonly requestGenId: number;
  readonly phase: 'prior' | 'diffusion' | 'reconstruction' | 'causal_nll' | 'done' | 'cancelled';
  readonly replicateIndex: number;
  readonly numReplicates: number;
  readonly completedDiffDraws: number;
  readonly totalDiffDraws: number;
  readonly completedRecDraws: number;
  readonly totalRecDraws: number;
  readonly fraction: number;
  readonly lPrior: number;
  readonly runningLDiff: number;
  readonly runningLRec: number;
  readonly maxSliceMs: number;
}

export interface SigmaModeDDiffDrawTelemetry {
  readonly drawIndex: number;
  readonly t: number;
  readonly gamma: number;
  readonly snrPrime: number;
  readonly integrand: number;
  readonly perTokenMse: Float64Array;
}

export interface SigmaModeDResult {
  readonly scale: SigmaModelScale;
  readonly weightHash: string;
  readonly candidateTokenIds: Int32Array;
  readonly candidateLen: number;
  readonly promptLen: number;
  readonly kappaFb: 1 | 2;
  readonly kDiff: number;
  readonly kRec: number;
  readonly gamma0: number;
  readonly gamma1: number;
  /** Finite minimum noise std `sigma_0 = sqrt(sigmoid(gamma_0)) > 0` at `t = 0` (Guard #2). */
  readonly sigma0: number;
  readonly lPrior: number;
  readonly deltaVarGamma1: number;
  readonly lDiff: number;
  readonly lRec: number;
  readonly nelbo: number;
  readonly nelboPerToken: number;
  readonly perTokenNelbo: Float64Array;
  readonly causalNll: number;
  readonly causalNllPerToken: number;
  readonly perTokenCausalNll: Float64Array;
  /** Bipolar per-token gap `nelbo_l - causalNll_l` (no universal `>=` inequality across untied streams). */
  readonly perTokenBipolarDelta: Float64Array;
  readonly hasNegativeGapToken: boolean;
  /** Single-run Welford SE over shared-offset stratified draws (`i.i.d. diagnostic approximation`, Guard #3). */
  readonly welfordSeIidApprox: number;
  readonly welfordSeLabel: 'i.i.d. diagnostic approximation';
  /** Unbiased multi-replicate SE across `R > 1` independent randomized-stratification replicates (`null` if `R === 1`). */
  readonly replicateSeUnbiased: number | null;
  readonly replicateNelbos: readonly number[];
  /** Exact `p @ E_tilde` contraction count (`264` for `kappa_fb=2`; `128` for `kappa_fb=1`). */
  readonly contractionCount: number;
  readonly totalForwardPasses: number;
  readonly consumedSnrPrime: true;
  readonly stratifiedOffsetU: number;
  readonly diffDraws: readonly SigmaModeDDiffDrawTelemetry[];
  readonly cancelled: boolean;
  readonly requestGenId: number;
  readonly maxSliceMs: number;
}

export interface SigmaModeDRankCandidate {
  readonly id: string;
  readonly label: string;
  readonly tokenIds: Int32Array;
  readonly text: string;
  readonly charLength: number;
  readonly tokenLength: number;
  readonly result: SigmaModeDResult;
  readonly nelboPerChar: number;
  readonly causalNllPerChar: number;
}
