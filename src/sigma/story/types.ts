/**
 * Headless Contracts for the 5-Act, 20-Beat `A-76` Guided Tour of
 * NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`src/sigma/story/types.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§11.3, §12, §15 SIGMA6).
 *
 * Locked Engineering & Scientific Invariants:
 *   - 100% pure headless TypeScript — ZERO DOM, WebGL execution, Node built-ins, or `Math.random()`.
 *   - ZERO imports from sibling apps (`twotower`, `diffusion`, `uni`, `dory`), `src/scene/sheetInspector.ts`,
 *     `src/ui/*`, `src/model/*`, `src/math/*`, `src/story/*`, or `src/main.ts`.
 *   - Isolated tour execution: the guided tour ALWAYS allocates and drives its own private `SigmaSession`,
 *     capturing an exact serializable `SigmaFreeExploreRestoreState` snapshot so exiting restores
 *     Free-Explore byte-for-byte with ZERO mutation to any external user `SigmaSession`.
 *   - 5 Acts, 20 canonical beats (`4 + 5 + 4 + 4 + 3 = 20`) spanning all 7 `Hybrid C+` views,
 *     culminating in the live View 4 -> View 7 exact continuous candidate token-ID handoff into
 *     Paper-Only `FP64` `M5` Mode D NELBO.
 *   - ZERO literal `Infinity`, `∞`, `NaN`, or `undefined` in any user-facing tour string or badge.
 */

import type {
  SigmaDrawerTabId,
  SigmaMasksLayerMode,
  SigmaModeDCandidateLen,
  SigmaModeDKappaFb,
  SigmaModeDScaleMode,
} from '../app/types';
import type { SigmaA68RegKind } from '../fixtures';
import type { SigmaModeCDrafterMode, SigmaModeCSchedule } from '../modeC';
import type {
  SigmaFormationZAxisMode,
  SigmaRepresentationStage,
  SigmaSceneOptionsByView,
  SigmaSceneValidationOptions,
  SigmaSpatial3DViewId,
  SigmaSpatialScene,
  SigmaSteeringSubtab,
  SigmaViewId,
} from '../scene/types';
import type { SigmaSession } from '../session';
import { SIGMA_BOS_TOKEN_ID } from '../spec';
import type {
  SigmaBasisMode,
  SigmaDmdVariant,
  SigmaExecutionCoord,
  SigmaExecutionPolicy,
  SigmaKvHistBytes,
  SigmaMaskKind,
  SigmaMode,
  SigmaModeDResult,
  SigmaModelScale,
  SigmaSamplerKind,
  SigmaTrajectorySource,
} from '../types';

// ============================================================================
// 1. LOCKED `A-76` GUIDED TOUR CONSTANTS & 5-ACT DESCRIPTORS (AUDIT §11.3)
// ============================================================================

/** Canonical total beat count for the `A-76` Guided Tour (`Audit §11.3`). */
export const SIGMA_TOUR_TOTAL_BEATS = 20 as const;

/** Canonical act count for the `A-76` Guided Tour (`Audit §11.3`). */
export const SIGMA_TOUR_TOTAL_ACTS = 5 as const;

/** Dedicated deterministic CRN seed for the guided tour's strictly isolated `SigmaSession`. */
export const SIGMA_TOUR_SEED = 0x5164a760 as const;

/** Deterministic clean prompt (`<s> the model stream latent sphere`) staged in the tour session. */
export const SIGMA_TOUR_PROMPT_TOKENS: readonly number[] = Object.freeze([
  SIGMA_BOS_TOKEN_ID,
  6,  // 'the'
  64, // 'model'
  67, // 'stream'
  70, // 'latent'
  75, // 'sphere'
]);

/** Canonical 5-Act identifiers for the `A-76` Guided Tour. */
export type SigmaTourActId =
  | 'act1_macro'
  | 'act2_representation'
  | 'act3_steering'
  | 'act4_masks_spec'
  | 'act5_formation_moded';

/** 1-indexed act number matching the 5 acts of `A-76`. */
export type SigmaTourActNumber = 1 | 2 | 3 | 4 | 5;

/** Result of handling an `Escape` key press inside the guided tour. */
export type SigmaTourEscapeAction = 'deferred' | 'exited' | 'noop';

/** Metadata descriptor for one act of the 5-Act `A-76` Guided Tour. */
export interface SigmaTourActDescriptor {
  readonly id: SigmaTourActId;
  readonly actNumber: SigmaTourActNumber;
  readonly actIndex: 0 | 1 | 2 | 3 | 4;
  readonly title: string;
  readonly shortTitle: string;
  readonly firstBeatIndex: number;
  readonly lastBeatIndex: number;
  readonly beatCount: number;
  readonly views: readonly SigmaViewId[];
  readonly summary: string;
}

/** Frozen 5-Act catalog matching `SIGMA0_ARCHITECTURE_AUDIT.md` §11.3 (`4 + 5 + 4 + 4 + 3 = 20` beats). */
export const SIGMA_TOUR_ACTS: readonly SigmaTourActDescriptor[] = Object.freeze([
  Object.freeze({
    id: 'act1_macro',
    actNumber: 1,
    actIndex: 0,
    title: 'Act I · Architecture & Opening Beat',
    shortTitle: 'Act I · Macro',
    firstBeatIndex: 0,
    lastBeatIndex: 3,
    beatCount: 4,
    views: Object.freeze(['macro'] as const),
    summary:
      'A-76 AR-to-Continuous opening morph, Layer-0 FP32 -> BF16 Cast Weir (0 AdaLN), 3B <-> 8B fixed-d_q/d_kv morph, and lossless Layer-N_L Zero-Out Ablation.',
  }),
  Object.freeze({
    id: 'act2_representation',
    actNumber: 2,
    actIndex: 1,
    title: 'Act II · Continuous Readout & 16D Sphere',
    shortTitle: 'Act II · Repr 16D',
    firstBeatIndex: 4,
    lastBeatIndex: 8,
    beatCount: 5,
    views: Object.freeze(['representation'] as const),
    summary:
      'Non-collapsible d -> V -> d_e hourglass with default-ON Op-LogitPost, A-11 nonlinearity curve, A-05 1x16 unfold with live rho_3(x), honest interior B^3 anchors + A-06 drag, and A-68 MS-SUSReg tangent repulsion.',
  }),
  Object.freeze({
    id: 'act3_steering',
    actNumber: 3,
    actIndex: 2,
    title: 'Act III · Affine Steering & Samplers',
    shortTitle: 'Act III · Steering',
    firstBeatIndex: 9,
    lastBeatIndex: 12,
    beatCount: 4,
    views: Object.freeze(['steering'] as const),
    summary:
      'Unsteered e_fb <- e_c emerald siphon + A-17 zero halving, A-14 Reachable Affine Steering Cone + A-16 2D disk inversion, A-41 CRN U1/U2/U3 comparator, and dual U1/U2 sign-flip thresholds.',
  }),
  Object.freeze({
    id: 'act4_masks_spec',
    actNumber: 4,
    actIndex: 3,
    title: 'Act IV · Masks, Stride & Self-Speculation',
    shortTitle: 'Act IV · Masks & Spec',
    firstBeatIndex: 13,
    lastBeatIndex: 16,
    beatCount: 4,
    views: Object.freeze(['masks', 'spec_kv'] as const),
    summary:
      'View 5 M3 1x prefix conservation (A-30), A-46 Commit Stride S < L_prime ribbon, View 6 Mode C III-A === III-B parity & lazy pending bonus shuttle, and A-54 +a / (L_prime - a) mismatch scissor.',
  }),
  Object.freeze({
    id: 'act5_formation_moded',
    actNumber: 5,
    actIndex: 4,
    title: 'Act V · Formation-to-Mode-D Capstone',
    shortTitle: 'Act V · Capstone',
    firstBeatIndex: 17,
    lastBeatIndex: 19,
    beatCount: 3,
    views: Object.freeze(['formation', 'mode_d'] as const),
    summary:
      'View 4 continuous formation & non-freezing braids handing its exact candidate token IDs seamlessly into View 7 Paper-Only FP64 M5 Mode D NELBO, closing on A-67 linear 5-mode rooflines up to T = 65,536.',
  }),
]);

// ============================================================================
// 2. BEAT SPECIFICATION & VIEW-SPECIFIC SCENE OVERRIDES
// ============================================================================

/**
 * View-specific declarative overrides applied by a guided tour beat across all 7 `Hybrid C+` views.
 * Strictly serializable (arrays rather than typed arrays) so beat specs remain immutable JSON-safe data.
 */
export interface SigmaTourBeatSceneOptions {
  // View 1 (`macro`) overrides
  readonly openingBeatMorph?: number;
  readonly focusLayerIndex?: number;
  readonly ablateLayerIndex?: number | null;
  readonly pruneLayerNL?: boolean;
  readonly showXRayPrecisionTint?: boolean;

  // View 2 (`representation`) overrides
  readonly stage?: SigmaRepresentationStage;
  readonly unfoldT?: number;
  readonly basisMode?: SigmaBasisMode;
  readonly showA11Proof?: boolean;
  readonly a11ScaleC?: number;
  readonly progressiveK?: number;
  readonly disableOutputPrior?: boolean;
  readonly terminalMapBypass?: boolean;
  readonly a68RegKind?: SigmaA68RegKind;
  readonly a68Steps?: number;
  readonly dragDeltaZ?: readonly number[];

  // View 3 (`steering`) overrides
  readonly subtab?: SigmaSteeringSubtab;
  readonly w?: number;
  readonly tau?: number;
  readonly wMax?: number;
  readonly tauMin?: number;
  readonly rClip?: number;
  readonly samplerKind?: SigmaSamplerKind;
  readonly dmdVariant?: SigmaDmdVariant;

  // View 4 (`formation`) overrides
  readonly zAxisMode?: SigmaFormationZAxisMode;
  readonly commitStrideS?: number;
  readonly formationSource?: SigmaTrajectorySource;
  readonly draggedSlotIndex?: number | null;
  readonly showParadigmCompare?: boolean;
  readonly topKBraids?: number;

  // View 5 (`masks`) overrides
  readonly masksKind?: SigmaMaskKind;
  readonly masksLayerMode?: SigmaMasksLayerMode;

  // View 6 (`spec_kv`) overrides
  readonly modeCSchedule?: SigmaModeCSchedule;
  readonly modeCDrafter?: SigmaModeCDrafterMode;
  readonly specKvBHistBytes?: SigmaKvHistBytes;
  readonly specKvForcedScissorA?: number | null;

  // View 7 (`mode_d`) overrides
  readonly modeDScale?: SigmaModeDScaleMode;
  readonly modeDLCand?: SigmaModeDCandidateLen;
  readonly modeDKappaFb?: SigmaModeDKappaFb;

  // Shared slot focus override (Views 2–3)
  readonly slotIndex?: number;
}

/** Complete immutable specification for one beat of the 20-beat `A-76` Guided Tour. */
export interface SigmaTourBeatSpec {
  readonly beatIndex: number;
  readonly beatNumber: number;
  readonly actId: SigmaTourActId;
  readonly actNumber: SigmaTourActNumber;
  readonly actTitle: string;
  readonly title: string;
  readonly subtitle: string;
  readonly narration: string;
  readonly viewId: SigmaViewId;
  readonly scale: SigmaModelScale;
  readonly mode: SigmaMode;
  readonly sceneOptions: SigmaTourBeatSceneOptions;
  readonly focusBadge: string;
  readonly keyTakeaway: string;
  readonly coordHint: string;
  readonly handoffFromView4?: boolean;
}

// ============================================================================
// 3. FREE-EXPLORE RESTORE SNAPSHOT & LIVE TOUR RUNTIME STATE
// ============================================================================

/**
 * Exact serializable snapshot of the user's Free-Explore UI state, active branch ID,
 * and KV cache lengths captured at `start(freeExploreState)`.
 * Deep-cloned on entry and exit so exiting the tour restores Free-Explore byte-for-byte
 * without EVER touching or mutating the user's Free-Explore `SigmaSession`.
 */
export interface SigmaFreeExploreRestoreState {
  readonly activeView: SigmaViewId;
  readonly modelScale: SigmaModelScale;
  readonly mode: SigmaMode;
  readonly policy: SigmaExecutionPolicy;
  readonly activeBranchId: string;
  readonly kvMaterializedLen: number;
  readonly committedLen: number;
  readonly windowIndex?: number;
  readonly stepIndex?: number;
  readonly representationStage?: SigmaRepresentationStage;
  readonly representationBasisMode?: SigmaBasisMode;
  readonly representationShowA11?: boolean;
  readonly representationA68Reg?: SigmaA68RegKind;
  readonly steeringSubtab?: SigmaSteeringSubtab;
  readonly steeringW?: number;
  readonly steeringTau?: number;
  readonly steeringSampler?: SigmaSamplerKind;
  readonly formationAxis?: SigmaFormationZAxisMode;
  readonly commitStrideS?: number;
  readonly formationSource?: SigmaTrajectorySource;
  readonly masksKind?: SigmaMaskKind;
  readonly masksLayerMode?: SigmaMasksLayerMode;
  readonly specKvBHistBytes?: SigmaKvHistBytes;
  readonly modeDLCand?: SigmaModeDCandidateLen;
  readonly modeDKappaFb?: SigmaModeDKappaFb;
  readonly modeDScale?: SigmaModeDScaleMode;
  readonly drawerOpen?: boolean;
  readonly drawerTab?: SigmaDrawerTabId;
  readonly macroFocusLayerIndex?: number;
  readonly macroAblateLayerIndex?: number | null;
  readonly macroOpeningBeatMorph?: number;
  readonly extraUiState?: Readonly<Record<string, unknown>>;
}

/** Live runtime state returned by `SigmaGuidedTourController`. */
export interface SigmaTourRuntimeState {
  readonly active: boolean;
  readonly beatIndex: number;
  readonly totalBeats: typeof SIGMA_TOUR_TOTAL_BEATS;
  readonly currentBeat: SigmaTourBeatSpec;
  /** Strictly isolated private `SigmaSession` allocated for the tour (`null` when inactive). */
  readonly tourSession: SigmaSession | null;
  /** Exact generated continuous candidate token IDs captured on Beat 18 and scored on Beat 19. */
  readonly handoffCandidateIds: readonly number[] | null;
  /** Decoded miniature vocabulary token strings corresponding 1-to-1 with `handoffCandidateIds`. */
  readonly handoffCandidateTokens: readonly string[] | null;
  /** Last validated 3D spatial scene (Views 1–4), or `null` on Native-2D Views 5–7 / inactive. */
  readonly lastScene: SigmaSpatialScene | null;
  /** Live synchronous `FP64` `M5` Mode D NELBO result for the View-4 candidate on Beats 19–20. */
  readonly lastModeDResult: SigmaModeDResult | null;
  /** Count of `Escape` key presses deferred while an interactive control/popover was focused. */
  readonly escapeDeferredCount: number;
  /** Deep-cloned Free-Explore snapshot awaiting byte-for-byte restore on `exit()`. */
  readonly freeExploreSnapshot: SigmaFreeExploreRestoreState | null;
  /** Active immutable 9-axis execution coordinate for the current beat (`null` when inactive). */
  readonly activeCoord: SigmaExecutionCoord | null;
}

// ============================================================================
// 4. SCENE DISPATCHER, CONTROLLER OPTIONS, CONTROLLER & VERIFICATION CONTRACTS
// ============================================================================

/** Headless 3D spatial scene dispatcher signature compatible with `buildSigmaSpatialScene`. */
export type SigmaTourSceneDispatcher = <TView extends SigmaSpatial3DViewId>(
  viewId: TView,
  session: SigmaSession,
  options?: Partial<SigmaSceneOptionsByView[TView]>,
  validationOptions?: SigmaSceneValidationOptions,
) => SigmaSpatialScene;

/** Configuration options for `createSigmaGuidedTour`. */
export interface SigmaGuidedTourOptions {
  /** Optional custom 3D scene dispatcher (defaults to validated `buildSigmaSpatialScene`). */
  readonly sceneDispatcher?: SigmaTourSceneDispatcher;
  /** Optional deterministic CRN root seed override (defaults to `SIGMA_TOUR_SEED`). */
  readonly seed?: number;
  /** Optional clean prompt token IDs for the isolated tour session (defaults to `SIGMA_TOUR_PROMPT_TOKENS`). */
  readonly promptTokenIds?: readonly number[];
  /** Optional Mode D diffusion draw count `K_diff` for Beat 19 synchronous handoff (default `16`). */
  readonly modeDKDiff?: number;
  /** Optional Mode D reconstruction draw count `K_rec` at finite `gamma_0` (default `8`, Guard #2). */
  readonly modeDKRec?: number;
  /** Optional Mode D self-conditioning pass multiplier `kappa_fb in {1, 2}` (default `2`, `C-3`). */
  readonly modeDKappaFb?: 1 | 2;
}

/** Stateful headless controller for the 5-Act, 20-Beat `A-76` Guided Tour. */
export interface SigmaGuidedTourController {
  /**
   * Starts the guided tour on a freshly allocated isolated `SigmaSession`, storing a deep clone
   * of `freeExploreState` so `exit()` restores Free-Explore byte-for-byte without mutating any
   * external user `SigmaSession`.
   */
  start(
    freeExploreState?: SigmaFreeExploreRestoreState,
    initialBeatIndex?: number,
  ): SigmaTourRuntimeState;
  /** Navigates to `index`, strictly clamped into `[0, 19]`. */
  goToBeat(index: number): SigmaTourRuntimeState;
  /** Advances to the next beat (clamped at Beat 20 / index `19`). */
  nextBeat(): SigmaTourRuntimeState;
  /** Steps back to the previous beat (clamped at Beat 1 / index `0`). */
  prevBeat(): SigmaTourRuntimeState;
  /** Jumps directly to the opening beat of `actId`. */
  goToAct(actId: SigmaTourActId): SigmaTourRuntimeState;
  /**
   * Handles an `Escape` key press during the tour:
   *   - Returns `'noop'` when the tour is inactive.
   *   - Returns `'deferred'` (incrementing `escapeDeferredCount`) when `isControlFocused === true`,
   *     so the first `Escape` closes an inner popover or blurs a focused control instead of exiting.
   *   - Exits cleanly and returns `'exited'` when `isControlFocused === false`.
   */
  handleEscapeKey(isControlFocused: boolean): SigmaTourEscapeAction;
  /** Exits the tour, releases the isolated tour session, and returns a deep clone of `freeExploreSnapshot`. */
  exit(): SigmaFreeExploreRestoreState | null;
  /** Returns the current immutable `SigmaTourRuntimeState` snapshot. */
  getState(): SigmaTourRuntimeState;
  /** Returns the tour's isolated private `SigmaSession`, or `null` when inactive. */
  getTourSession(): SigmaSession | null;
  /** Returns the frozen 20-beat canonical `A-76` beat roster. */
  getBeatList(): readonly SigmaTourBeatSpec[];
}

/** Per-beat verification record produced by `runSigmaWalkthroughVerification`. */
export interface SigmaWalkthroughBeatCheck {
  readonly beatIndex: number;
  readonly beatNumber: number;
  readonly actId: SigmaTourActId;
  readonly viewId: SigmaViewId;
  readonly scale: SigmaModelScale;
  readonly mode: SigmaMode;
  readonly is3D: boolean;
  readonly sceneValidated: boolean;
  readonly atlasByteLength: number;
  readonly nonFiniteFloatCount: number;
  readonly forbiddenStringFound: string | null;
  readonly modeDExecuted: boolean;
  readonly handoffMatched: boolean | null;
  readonly errors: readonly string[];
}

/** Full 20-beat headless verification report returned by `runSigmaWalkthroughVerification`. */
export interface SigmaWalkthroughVerificationReport {
  readonly ok: boolean;
  readonly totalBeatsVerified: number;
  readonly actsCovered: readonly SigmaTourActId[];
  readonly viewsCovered: readonly SigmaViewId[];
  readonly maxSingleViewAtlasBytes: number;
  readonly totalDistinct3DAtlasBytes: number;
  readonly within512KiBAtlasBudget: boolean;
  readonly tourMemoryBytes: number;
  readonly within12MiBSessionCap: boolean;
  readonly beat18CandidateIds: readonly number[];
  readonly beat19ScoredIds: readonly number[];
  readonly beat18To19ExactTokenHandoff: boolean;
  readonly beat19ModeDNelbo: number | null;
  readonly beat19ConsumedSnrPrime: boolean;
  readonly beat19Sigma0Positive: boolean;
  readonly beat19HasBipolarDeltaArray: boolean;
  readonly freeExploreRestoreExact: boolean;
  readonly escapeDeferralVerified: boolean;
  readonly forbiddenStringCount: number;
  readonly beatChecks: readonly SigmaWalkthroughBeatCheck[];
  readonly errors: readonly string[];
}
