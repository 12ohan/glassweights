/**
 * Headless 5-Act, 20-Beat `A-76` Guided Tour Controller & Canonical Beat Catalog for
 * NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`src/sigma/story/guidedTour.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§11.3, §12, §15 SIGMA6).
 *
 * Architecture & Non-Negotiable Guards:
 *   - 100% pure headless TypeScript — ZERO DOM, WebGL execution, Node built-ins, or `Math.random()`.
 *   - ZERO imports from sibling apps (`twotower`, `diffusion`, `uni`, `dory`), `src/scene/sheetInspector.ts`,
 *     `src/ui/*`, `src/model/*`, `src/math/*`, `src/story/*`, or `src/main.ts`.
 *   - Strictly isolated `SigmaSession`: `createSigmaGuidedTour()` allocates its own private 3-branch
 *     `SigmaSession` (`tour_3b_mode_a`, `tour_8b_mode_a`, `tour_3b_mode_c`, within `MAX_SIGMA_BRANCHES = 3`
 *     and `<= 12.00 MiB` RAM) on `start()` and NEVER receives or mutates any external Free-Explore session.
 *   - Exact byte-for-byte Free-Explore restore: deep-clones `freeExploreState` on `start()` and returns an
 *     independent deep clone on `exit()`.
 *   - `Escape` deferral: `handleEscapeKey(true)` defers exit and increments `escapeDeferredCount` while an
 *     interactive control or popover is focused; `handleEscapeKey(false)` exits cleanly.
 *   - Live Act V Handoff (Beat 18 -> Beat 19): extracts the EXACT continuous block candidate token IDs from
 *     the tour session's View-4 Mode A trace on Beat 18 and runs synchronous Paper-Only `FP64` `M5` Mode D
 *     NELBO on those exact token IDs on Beat 19 (finite `gamma_0`, Mode-D exclusive `SNR'(t)`, bipolar
 *     `Delta_cross,l`).
 *   - ZERO literal `Infinity`, `∞`, `NaN`, or `undefined` in ANY user-facing copy, badge, or hint.
 */

import type {
  SigmaAppState,
  SigmaGuidedTourHook,
  SigmaTourActId as SigmaAppTourActId,
  SigmaTourBeatSnapshot,
} from '../app/types';
import { runModeDSync, type SigmaModeDResultEx } from '../modeD';
import { deriveSigmaSeed } from '../prng';
import { buildSigmaSpatialScene } from '../scene';
import {
  isSigmaSpatial3DView,
  type SigmaFormationSceneOptions,
  type SigmaMacroSceneOptions,
  type SigmaRepresentationSceneOptions,
  type SigmaSpatialScene,
  type SigmaSteeringSceneOptions,
} from '../scene/types';
import { createSigmaSession, type SigmaBranchState, type SigmaSession } from '../session';
import { createExecutionCoord, decodeSigmaToken } from '../spec';
import type { SigmaExecutionCoord, SigmaModeDResult } from '../types';
import {
  SIGMA_TOUR_ACTS,
  SIGMA_TOUR_PROMPT_TOKENS,
  SIGMA_TOUR_SEED,
  SIGMA_TOUR_TOTAL_BEATS,
  type SigmaFreeExploreRestoreState,
  type SigmaGuidedTourController,
  type SigmaGuidedTourOptions,
  type SigmaTourActDescriptor,
  type SigmaTourActId,
  type SigmaTourBeatSpec,
  type SigmaTourEscapeAction,
  type SigmaTourRuntimeState,
  type SigmaTourSceneDispatcher,
} from './types';

// ============================================================================
// 1. INTERNAL BRANCH IDS & DEFAULT MODE D PARAMETERS FOR ISOLATED TOUR SESSION
// ============================================================================

const TOUR_BRANCH_3B_MODE_A = 'tour_3b_mode_a' as const;
const TOUR_BRANCH_8B_MODE_A = 'tour_8b_mode_a' as const;
const TOUR_BRANCH_3B_MODE_C = 'tour_3b_mode_c' as const;

const DEFAULT_TOUR_MODE_D_K_DIFF = 16 as const;
const DEFAULT_TOUR_MODE_D_K_REC = 8 as const;
const DEFAULT_TOUR_MODE_D_KAPPA_FB = 2 as const;

/** Fixed deterministic 16D drag vectors for Beat 8 (`A-06`) and Beat 18 (`A-45`). */
const BEAT_8_A06_DRAG_DELTA: readonly number[] = Object.freeze([
  0.18, -0.12, 0.09, 0.04, -0.05, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
]);

const BEAT_18_A45_DRAG_DELTA: readonly number[] = Object.freeze([
  0.22, -0.14, 0.11, -0.06, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
]);

// ============================================================================
// 2. CANONICAL 5-ACT, 20-BEAT `A-76` GUIDED TOUR ROSTER (AUDIT §11.3)
// ============================================================================

const ACT1_TITLE = SIGMA_TOUR_ACTS[0]!.title;
const ACT2_TITLE = SIGMA_TOUR_ACTS[1]!.title;
const ACT3_TITLE = SIGMA_TOUR_ACTS[2]!.title;
const ACT4_TITLE = SIGMA_TOUR_ACTS[3]!.title;
const ACT5_TITLE = SIGMA_TOUR_ACTS[4]!.title;

/**
 * Authoritative 20-beat `A-76` Guided Tour specification spanning all 5 acts and all 7 `Hybrid C+` views:
 *   - Act I   (Beats  1–4):  View 1 `macro` (3D)
 *   - Act II  (Beats  5–9):  View 2 `representation` (3D)
 *   - Act III (Beats 10–13): View 3 `steering` (3D)
 *   - Act IV  (Beats 14–17): View 5 `masks` (2D) & View 6 `spec_kv` (2D)
 *   - Act V   (Beats 18–20): View 4 `formation` (3D) -> View 7 `mode_d` (2D) exact candidate handoff
 */
export const SIGMA_GUIDED_TOUR_BEATS: readonly SigmaTourBeatSpec[] = Object.freeze([
  // --------------------------------------------------------------------------
  // ACT I — ARCHITECTURE & OPENING BEAT (BEATS 1–4, VIEW 1 `macro`)
  // --------------------------------------------------------------------------
  Object.freeze({
    beatIndex: 0,
    beatNumber: 1,
    actId: 'act1_macro',
    actNumber: 1,
    actTitle: ACT1_TITLE,
    title: 'A-76 AR-to-Continuous Opening Beat',
    subtitle: 'Morphing from Stream-1 causal AR into weight-tied dual-stream continuous diffusion',
    narration:
      'Sigma begins as a standard causal decoder (Stream 1, M1) and unfolds the exact same 26-layer backbone into a dual-stream continuous block-diffusion engine (Stream 2). Both streams share 100% of attention and SwiGLU weights, while only discrete committed token IDs cross the Return Valve into the persistent clean KV slab.',
    viewId: 'macro',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      openingBeatMorph: 0.35,
      focusLayerIndex: 13,
      ablateLayerIndex: null,
      pruneLayerNL: true,
    }),
    focusBadge: 'A-76 OPENING MORPH · WEIGHT-TIED DUAL STREAM',
    keyTakeaway:
      'One weight-tied transformer serves causal AR and continuous block diffusion; transient noisy Stream-2 K/V never writes to persistent Stream-1 KV.',
    coordHint: '3B C1 (26L) · Mode A · Opening morph 0.35 · Stream 1 M1 <-> Stream 2 M3',
  }),
  Object.freeze({
    beatIndex: 1,
    beatNumber: 2,
    actId: 'act1_macro',
    actNumber: 1,
    actTitle: ACT1_TITLE,
    title: 'Layer-0 FP32 -> BF16 Cast Weir (Zero AdaLN)',
    subtitle: 'z_var variance rescaling and sinusoidal gamma blending finish before Layer 1',
    narration:
      'Unlike DiT backbones that inject per-layer AdaLN modulations across every block, Sigma concentrates all continuous-diffusion conditioning at Layer 0. Noisy 16D latents are variance-rescaled as x_in = z_t / sqrt(z_var) with z_var = alpha^2 / d_e + sigma^2, blended with unsteered self-conditioning e_fb and sinusoidal log-NSR gamma in FP32, and cast once across the Layer-0 FP32 -> BF16 Weir — leaving 0 AdaLN blocks in Layers 1..26.',
    viewId: 'macro',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      openingBeatMorph: 1.0,
      focusLayerIndex: 1,
      ablateLayerIndex: null,
      pruneLayerNL: true,
    }),
    focusBadge: 'LAYER-0 CAST WEIR · 0 ADALN IN L1..L26',
    keyTakeaway:
      'Layer-0 z_var rescaling + FP32 -> BF16 Cast Weir keeps Layers 1..26 structurally identical to standard GQA-SwiGLU AR blocks with zero AdaLN.',
    coordHint: '3B C1 (26L) · Mode A · Layer-0 Weir -> L1 focus · 0 AdaLN',
  }),
  Object.freeze({
    beatIndex: 2,
    beatNumber: 3,
    actId: 'act1_macro',
    actNumber: 1,
    actTitle: ACT1_TITLE,
    title: '3B <-> 8B Fixed-d_q / d_kv Spine Morph',
    subtitle: '8B grows to 34L d=4096 while locking d_q=4096 and d_kv=1024',
    narration:
      'Switching from 3B (26L, d=3072 prod / d=24 mini C1) to 8B (34L, d=4096 prod / d=32 mini C2) expands depth and SwiGLU width while holding attention query and KV projection widths fixed at d_q = 4096 and d_kv = 1024 (GQA 32:8, d_h = 128). Auxiliary continuous diffusion adapters remain below 0.06% of whole-model production weights (0.056% in 3B, 0.028% in 8B).',
    viewId: 'macro',
    scale: '8b',
    mode: 'A',
    sceneOptions: Object.freeze({
      openingBeatMorph: 1.0,
      focusLayerIndex: 17,
      ablateLayerIndex: null,
      pruneLayerNL: true,
    }),
    focusBadge: '3B <-> 8B MORPH · LOCKED d_q=4096, d_kv=1024',
    keyTakeaway:
      '3B -> 8B scales layers (26 -> 34) and hidden width (3072 -> 4096) with locked GQA projection geometry (d_q=4096, d_kv=1024) and < 0.06% aux parameters.',
    coordHint: '8B C2 (34L, d=32 mini / 4096 prod) · Mode A · L17 focus · Fixed GQA width',
  }),
  Object.freeze({
    beatIndex: 3,
    beatNumber: 4,
    actId: 'act1_macro',
    actNumber: 1,
    actTitle: ACT1_TITLE,
    title: 'Live Layer-N_L Zero-Out Ablation (A-25)',
    subtitle: 'Exact 0.000000 output delta while saving 94.59% (3B) / 96.15% (8B) dead dense work',
    narration:
      'At physical final Layer N_L (Layer 26 in 3B, Layer 34 in 8B), clean M4/M1 history rows write their final K/V slices and then feed zero downstream consumers. Zeroing Operators 4..10 on those dead clean rows produces an exact 0.000000 delta on readout logits and persistent KV slabs while eliminating 35/37 (94.59% in 3B) or 25/26 (96.15% in 8B) of Layer-N_L dense compute.',
    viewId: 'macro',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      openingBeatMorph: 1.0,
      focusLayerIndex: 26,
      ablateLayerIndex: 26,
      pruneLayerNL: true,
    }),
    focusBadge: 'LAYER-N_L PRUNED · 0.000000 DELTA · 94.59% SAVED',
    keyTakeaway:
      'Consumer-reachability pruning at Layer N_L zeroes Ops 4..10 on dead clean rows with exact 0.000000 delta, saving 94.59% (3B) / 96.15% (8B) dead dense FLOPs.',
    coordHint: '3B C1 (26L) · Mode A · Layer 26 ablated (Ops 4..10 zeroed) · Lossless cap',
  }),

  // --------------------------------------------------------------------------
  // ACT II — CONTINUOUS READOUT & 16D SPHERE (BEATS 5–9, VIEW 2 `representation`)
  // --------------------------------------------------------------------------
  Object.freeze({
    beatIndex: 4,
    beatNumber: 5,
    actId: 'act2_representation',
    actNumber: 2,
    actTitle: ACT2_TITLE,
    title: 'Exploded d -> V -> d_e Hourglass & Op-LogitPost',
    subtitle: 'Default-ON FP32 matched-filter output prior upstream of the Terminal MAP Bypass Shutter',
    narration:
      'Stage 1/3 explodes the continuous readout bottleneck h -> logits (V) -> softmax p -> expected embedding e_c = p @ E_tilde in B^16. Default-ON FP32 Op-LogitPost injects the matched-filter likelihood (alpha / sigma^2) z_t @ E_tilde^T upstream of the Terminal MAP Bypass Shutter, so both intermediate continuous expectations and final greedy argmax inherit the exact Gaussian observation likelihood.',
    viewId: 'representation',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      stage: 'readout',
      unfoldT: 0.0,
      basisMode: 'trajectory',
      showA11Proof: false,
      disableOutputPrior: false,
      terminalMapBypass: true,
      slotIndex: 0,
    }),
    focusBadge: 'STAGE 1/3 READOUT · OP-LOGITPOST ON · MAP BYPASS',
    keyTakeaway:
      'Default-ON FP32 Op-LogitPost adds (alpha/sigma^2) z_t @ E_tilde^T before the Terminal MAP Bypass Shutter, coupling noisy z_t to posterior logits.',
    coordHint: '3B C1 · View 2 Stage 1/3 (readout) · Op-LogitPost ON · Slot 0',
  }),
  Object.freeze({
    beatIndex: 5,
    beatNumber: 6,
    actId: 'act2_representation',
    actNumber: 2,
    actTitle: ACT2_TITLE,
    title: 'A-11 Scaling-Homogeneity Nonlinearity Curve',
    subtitle: 'Curved locus e_c(c) stays inside conv(S^15) while linear ray c * e_c(1) escapes',
    narration:
      'Can the d -> V -> d_e readout ever be collapsed into a single d -> d_e linear matrix? Scaling the pre-readout hidden vector by c > 0 proves the answer is no: softmax(c * l_head + l_prior) @ E_tilde traces a curved, bounded path strictly inside the convex hull conv(S^15) toward the argmax anchor, diverging sharply from the unbounded linear ray c * e_c(1).',
    viewId: 'representation',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      stage: 'readout',
      unfoldT: 0.0,
      basisMode: 'trajectory',
      showA11Proof: true,
      a11ScaleC: 2.5,
      slotIndex: 0,
    }),
    focusBadge: 'A-11 PROOF · NON-COLLAPSIBLE CONV(S^15) CURVE',
    keyTakeaway:
      'A-11 proves d -> V -> d_e is strictly non-collapsible: e_c(c) bends inside conv(S^15) rather than scaling linearly as c * e_c(1).',
    coordHint: '3B C1 · View 2 Stage 1/3 · A-11 scaling curve ON (c = 2.5) · Slot 0',
  }),
  Object.freeze({
    beatIndex: 6,
    beatNumber: 7,
    actId: 'act2_representation',
    actNumber: 2,
    actTitle: ACT2_TITLE,
    title: 'A-05 1x16 Unfold Morph & Live rho_3(x)',
    subtitle: 'Vector-to-point spatial transition reporting exact retained energy beside 18.75% ref',
    narration:
      'Stage 2/3 performs the A-05 single-canvas morph, unfolding the 1x16 RG32F latent strip into a 3D point via an FP64 orthonormal basis Q_3. Rather than claiming a fixed projection loss, Sigma computes live per-vector retained energy rho_3(x) = ||Q_3^T x||^2 / ||x||^2 right beside the 3/16 = 18.75% isotropic reference baseline.',
    viewId: 'representation',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      stage: 'unfold',
      unfoldT: 0.5,
      basisMode: 'trajectory',
      showA11Proof: false,
      slotIndex: 0,
    }),
    focusBadge: 'STAGE 2/3 UNFOLD · LIVE rho_3(x) VS 18.75% REF',
    keyTakeaway:
      'A-05 unfolds 1x16 RG32F vectors linearly through FP64 Q_3 and reports exact live rho_3(x) alongside the 18.75% (3/16) isotropic reference.',
    coordHint: '3B C1 · View 2 Stage 2/3 (unfold, t=0.50) · FP64 Q_3 projection',
  }),
  Object.freeze({
    beatIndex: 7,
    beatNumber: 8,
    actId: 'act2_representation',
    actNumber: 2,
    actTitle: ACT2_TITLE,
    title: '3-Zone Concentric Hypersphere & A-06 Dual-Path Drag',
    subtitle: 'Honest interior B^3 anchors (RMS projected radius 0.4330, zero S^2 re-norm)',
    narration:
      'Stage 3/3 reveals Sigma\'s three concentric zones: noisy ambient z_t in R^16, unit-sphere anchors E_tilde on S^15, and unnormalized expectation e_c inside B^16. Projected linearly via Q_3 with ZERO radial S^2 re-normalization, unit anchors sit honestly inside B^3 with RMS projected radius sqrt(3/16) = 0.4330, while A-06 drag perturbs both the Layer-0 continuous input and Op-LogitPost.',
    viewId: 'representation',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      stage: 'geometry',
      unfoldT: 1.0,
      basisMode: 'trajectory',
      showA11Proof: false,
      slotIndex: 0,
      dragDeltaZ: BEAT_8_A06_DRAG_DELTA,
    }),
    focusBadge: 'STAGE 3/3 GEOMETRY · RMS RADIUS 0.4330 · ZERO S^2 RE-NORM',
    keyTakeaway:
      'Unit S^15 anchors project inside B^3 at RMS projected radius 0.4330 (zero S^2 re-norm); A-06 drag updates both Layer-0 input and Op-LogitPost.',
    coordHint: '3B C1 · View 2 Stage 3/3 (geometry) · Interior B^3 anchors · A-06 drag',
  }),
  Object.freeze({
    beatIndex: 8,
    beatNumber: 9,
    actId: 'act2_representation',
    actNumber: 2,
    actTitle: ACT2_TITLE,
    title: 'A-68 MS-SUSReg Tangent Repulsion & Unit Retraction',
    subtitle: 'On-sphere tangent-plane separation followed by mandatory retraction onto ||e||_2 = 1',
    narration:
      'To keep 16D vocabulary embeddings uniformly separated across S^15 during representation learning, MS-SUSReg computes multi-scale kernel repulsion forces, projects every gradient onto the tangent plane T_e S^15, and applies mandatory unit-sphere retraction e / ||e||_2 at every step — maximizing minimum pairwise distance and effective rank without ever leaving S^15.',
    viewId: 'representation',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      stage: 'geometry',
      unfoldT: 1.0,
      basisMode: 'vocab_svd',
      showA11Proof: false,
      a68RegKind: 'ms_susreg',
      a68Steps: 12,
      slotIndex: 0,
    }),
    focusBadge: 'A-68 MS-SUSREG · TANGENT REPULSION + S^15 RETRACT',
    keyTakeaway:
      'A-68 MS-SUSReg repels embeddings along tangent planes of S^15 and retracts every iterate back onto the unit sphere to preserve uniform angular packing.',
    coordHint: '3B C1 · View 2 Stage 3/3 · Vocab SVD basis · A-68 ms_susreg (12 steps)',
  }),

  // --------------------------------------------------------------------------
  // ACT III — AFFINE STEERING & SAMPLERS (BEATS 10–13, VIEW 3 `steering`)
  // --------------------------------------------------------------------------
  Object.freeze({
    beatIndex: 9,
    beatNumber: 10,
    actId: 'act3_steering',
    actNumber: 3,
    actTitle: ACT3_TITLE,
    title: 'Unsteered e_fb <- e_c Emerald Siphon & A-17 Zero-Halving',
    subtitle: 'Self-conditioning captures clean e_c before CFG; packed CFG preserves all contraction rows',
    narration:
      'Before any classifier-free guidance or score temperature modifies the denoising target, the emerald siphon taps the unsteered conditional expectation e_fb <- e_c for the next step\'s Layer-0 feedback. Simultaneously, A-17 verifies zero contraction-row halving: unguided or score-temp runs execute L_prime softmax rows while packed M3 CFG executes full 2*L_prime conditional and unconditional rows.',
    viewId: 'steering',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      subtab: 'self_cond',
      w: 2.0,
      tau: 0.75,
      rClip: 2.5,
      samplerKind: 'U2_ddim',
      slotIndex: 0,
    }),
    focusBadge: 'EMERALD SIPHON e_fb <- e_c · A-17 ZERO HALVING',
    keyTakeaway:
      'Layer-0 feedback always receives unsteered e_fb <- e_c prior to steering; A-17 confirms zero contraction-row halving across CFG modes.',
    coordHint: '3B C1 · View 3 subtab self_cond · w=2.0, tau=0.75 · Unsteered SC',
  }),
  Object.freeze({
    beatIndex: 10,
    beatNumber: 11,
    actId: 'act3_steering',
    actNumber: 3,
    actTitle: ACT3_TITLE,
    title: 'A-14 Reachable Affine Steering Cone & A-16 2D Disk Inversion',
    subtitle: 'Cone rooted at e_c in B^16 clipped at R_clip = 2.5 with Guard #5 rank 2|1|0 solve',
    narration:
      'Embedding-space CFG (w >= 1) and score temperature (tau in (0, 1]) combine as a 2-ray affine combination rooted at e_c in B^16: e_hat = e_c + ((w - 1)/tau) u + (1/tau - 1) v (lambda_u = (w - 1)/tau, lambda_v = 1/tau - 1), clipped cleanly at R_clip = 2.5. The paired A-16 2D coplanar section disk solves the exact Gram system to invert dragged targets back into (w, tau) under Guard #5\'s explicit rank 2 | 1 | 0 gate.',
    viewId: 'steering',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      subtab: 'cfg',
      w: 2.5,
      tau: 0.7,
      rClip: 2.5,
      samplerKind: 'U2_ddim',
      slotIndex: 0,
    }),
    focusBadge: 'A-14 CONE R_CLIP=2.5 · A-16 2D (w, tau) DISK',
    keyTakeaway:
      'CFG + score temperature spans a Reachable Affine Steering Cone rooted at e_c (clipped at R_clip=2.5) with exact rank-gated 2D (w, tau) inversion.',
    coordHint: '3B C1 · View 3 subtab cfg · w=2.5, tau=0.70, R_clip=2.5 · Guard #5 rank gate',
  }),
  Object.freeze({
    beatIndex: 11,
    beatNumber: 12,
    actId: 'act3_steering',
    actNumber: 3,
    actTitle: ACT3_TITLE,
    title: 'A-41 CRN U1 / U2 / U3 Sampler Comparator',
    subtitle: 'Common random numbers contrasting DDPM (U1), deterministic DDIM (U2), and Phased DMD (U3)',
    narration:
      'Feeding identical CRN Gaussian draws into all three samplers isolates how update geometry drives convergence: U1 DDPM adds stochastic reverse noise at every transition, U2 DDIM traces deterministic piecewise-linear updates through the exact same variance-preserving schedule, and U3 Phased DMD jumps directly across coarse noise phases (Paper Alg. 3 M phases vs HF M+1).',
    viewId: 'steering',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      subtab: 'sampler',
      w: 2.0,
      tau: 0.75,
      rClip: 2.5,
      samplerKind: 'U2_ddim',
      dmdVariant: 'paper_alg3_M',
      slotIndex: 0,
    }),
    focusBadge: 'A-41 CRN COMPARATOR · U1 DDPM / U2 DDIM / U3 DMD',
    keyTakeaway:
      'CRN pairing exposes piecewise-linear U1/U2 trajectories versus few-phase U3 DMD jump stems on identical initial noise.',
    coordHint: '3B C1 · View 3 subtab sampler · U1/U2/U3 CRN tracks · Paper Alg. 3',
  }),
  Object.freeze({
    beatIndex: 12,
    beatNumber: 13,
    actId: 'act3_steering',
    actNumber: 3,
    actTitle: ACT3_TITLE,
    title: 'Dual Sign-Flip Thresholds & A-37 Shape-Independence',
    subtitle: 'U1 flips at tau < kappa while U2 flips at tau < eta; G1/G2/G3 preserve alpha^2 + sigma^2 = 1',
    narration:
      'Lowering score temperature to tau = 0.25 reveals why U1 DDPM and U2 DDIM do not share one stability cutoff: U1 reverses its z_t coefficient when tau < kappa, whereas U2 reverses when tau < eta. Meanwhile, A-37 demonstrates that G2 (uniform-gamma) and G3 (EDM rho) are shape-independent of the learned Bernstein schedule gamma_tilde_psi, whereas G1 evaluates through learned gamma(t_i) — and all three grids sit strictly on the variance-preserving unit-power circle alpha^2 + sigma^2 = 1.',
    viewId: 'steering',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      subtab: 'score_temp',
      w: 2.0,
      tau: 0.25,
      rClip: 2.5,
      samplerKind: 'U1_ddpm',
      slotIndex: 0,
    }),
    focusBadge: 'DUAL SIGN-FLIP · U1 tau<kappa / U2 tau<eta · A-37',
    keyTakeaway:
      'Aggressive score temperature tau = 0.25 separates U1 (tau < kappa) and U2 (tau < eta) sign-flip boundaries while G1/G2/G3 remain on alpha^2 + sigma^2 = 1.',
    coordHint: '3B C1 · View 3 subtab score_temp · tau=0.25, U1_ddpm · A-37 unit power',
  }),

  // --------------------------------------------------------------------------
  // ACT IV — MASKS, STRIDE & SELF-SPECULATION (BEATS 14–17, VIEWS 5 & 6)
  // --------------------------------------------------------------------------
  Object.freeze({
    beatIndex: 13,
    beatNumber: 14,
    actId: 'act4_masks_spec',
    actNumber: 4,
    actTitle: ACT4_TITLE,
    title: 'View 5 M3 1x Prefix Conservation (A-30 M3 <-> M3-alt)',
    subtitle: 'Quarantining unconditional branch U conserves +L_prime * T attention pairs per step',
    narration:
      'Switching to Native-2D View 5 (WebGL2 idle, 0 B atlas), the L-shaped dual-stream mask atlas compares canonical packed M3 against naive M3-alt. Because unconditional branch U attends solely within U and never touches the cached clean prefix 0..T-1, M3 preserves strict 1x prefix reads and saves exactly +L_prime * T attention pairs on every CFG step.',
    viewId: 'masks',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      masksKind: 'M3',
      masksLayerMode: 'layer_nl_pruned',
      commitStrideS: 8,
    }),
    focusBadge: 'VIEW 5 M3 ATLAS · 1x PREFIX · +L_PRIME*T CONSERVED',
    keyTakeaway:
      'Canonical packed M3 isolates unconditional U from the clean prefix, conserving +L_prime * T attention pairs over M3-alt.',
    coordHint: '3B C1 · View 5 [2D] Masks · M3 vs M3-alt · Layer-N_L clean-row blackout',
  }),
  Object.freeze({
    beatIndex: 14,
    beatNumber: 15,
    actId: 'act4_masks_spec',
    actNumber: 4,
    actTitle: ACT4_TITLE,
    title: 'A-46 Commit Stride S < L_prime Multi-Window Ribbon',
    subtitle: 'S = 4 exposes true (N+1)/S NFE per token including terminal MAP versus nominal N/S',
    narration:
      'Setting commit stride S = 4 on an L_prime = 8 window commits the leading 4 slots through the Return Valve while keeping the trailing 4 slots as bidirectional lookahead. The A-46 ribbon tracks fused M4 clean-commit piggybacking on Step 0 and contrasts exact true NFE/token (N + 1) / S — accounting for the terminal MAP evaluation — against the nominal N / S underestimate.',
    viewId: 'masks',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      masksKind: 'M4',
      masksLayerMode: 'layer_nl_pruned',
      commitStrideS: 4,
    }),
    focusBadge: 'A-46 STRIDE S=4 < L_PRIME=8 · TRUE (N+1)/S NFE',
    keyTakeaway:
      'Commit stride S = 4 trades trailing lookahead for amortized cost, with exact NFE/token equal to (N+1)/S rather than nominal N/S.',
    coordHint: '3B C1 · View 5 [2D] Masks · Fused M4 · Commit stride S = 4',
  }),
  Object.freeze({
    beatIndex: 15,
    beatNumber: 16,
    actId: 'act4_masks_spec',
    actNumber: 4,
    actTitle: ACT4_TITLE,
    title: 'Mode C III-A === III-B Parity & Pending Bonus Shuttle',
    subtitle: 'Lazy k_pend = 1 bonus shuttle versus HF eager k_pend = 0 with exact verified parity',
    narration:
      'In Native-2D View 6 (Spec & KV), Mode C uses Stream 2 as a self-speculative multi-token drafter verified by Stream 1\'s exact causal head. Paper schedules III-A (2 calls: fused 1+L_prime bonus+draft plus causal L_prime verify) and III-B (3 decoupled calls: bonus, draft, verify) yield bit-exact verified tokens and pair counts while shuttling the bonus token lazily (k_pend = 1) into the next round — unlike HF\'s eager k_pend = 0 materialization.',
    viewId: 'spec_kv',
    scale: '3b',
    mode: 'C',
    sceneOptions: Object.freeze({
      modeCSchedule: 'III-A',
      modeCDrafter: 'paper_lora',
      specKvBHistBytes: 2,
      specKvForcedScissorA: null,
    }),
    focusBadge: 'VIEW 6 MODE C · III-A === III-B · k_pend = 1 LAZY',
    keyTakeaway:
      'Schedules III-A and III-B achieve exact verification parity with lazy k_pend = 1 bonus shuttling versus HF eager k_pend = 0.',
    coordHint: '3B C1 · View 6 [2D] Spec & KV · Mode C III-A · Paper Pass-1 LoRA',
  }),
  Object.freeze({
    beatIndex: 16,
    beatNumber: 17,
    actId: 'act4_masks_spec',
    actNumber: 4,
    actTitle: ACT4_TITLE,
    title: 'A-54 Mismatch Scissor (+a / L_prime - a) & KV Ratio',
    subtitle: 'Retains strictly +a KV entries (NEVER +(a+1)) with a=0 bonus-origin wire & 3,328x/4,352x KV-to-latent ratio',
    narration:
      'Dragging the A-54 Mismatch Scissor to a = 0 highlights Mode C\'s ironclad KV rule: after verifying L_prime drafts, Sigma retains strictly +a accepted draft KV entries and evicts L_prime - a trailing slots — NEVER +(a+1) — routing the a = 0 bonus token directly from Row 0\'s live logits. Meanwhile, the KV telemetry bar reports the exact per-token KV-to-latent element ratio 2 * N_L * d_kv / d_e = 3,328x (3B) / 4,352x (8B) alongside the b_hist-parameterized byte ratio comparing persistent O(T) KV against transient O(L_prime) continuous scratch.',
    viewId: 'spec_kv',
    scale: '3b',
    mode: 'C',
    sceneOptions: Object.freeze({
      modeCSchedule: 'III-A',
      modeCDrafter: 'paper_lora',
      specKvBHistBytes: 2,
      specKvForcedScissorA: 0,
    }),
    focusBadge: 'A-54 SCISSOR +a / L_PRIME-a · 3,328x / 4,352x KV',
    keyTakeaway:
      'Mode C retains strictly +a KV slots (NEVER +(a+1)), wires a = 0 bonus emission from Row 0, and reports the 3,328x (3B) / 4,352x (8B) per-token KV-to-latent element ratio alongside the b_hist-parameterized persistent-vs-scratch byte ratio.',
    coordHint: '3B C1 · View 6 [2D] Spec & KV · A-54 Scissor a=0 · O(T) vs O(L_prime) KV',
  }),

  // --------------------------------------------------------------------------
  // ACT V — FORMATION-TO-MODE-D CAPSTONE (BEATS 18–20, VIEW 4 -> VIEW 7)
  // --------------------------------------------------------------------------
  Object.freeze({
    beatIndex: 17,
    beatNumber: 18,
    actId: 'act5_formation_moded',
    actNumber: 5,
    actTitle: ACT5_TITLE,
    title: 'View 4 Formation, Non-Freezing Braids & A-45 Lookahead',
    subtitle: 'Piecewise-linear q_1^T x tracks, Guard #1 0.9 post-hoc ranks, and doomed-slot drag',
    narration:
      'Returning to True-3D View 4 (Formation & Braids), every slot evolves continuously without mid-window hard token freezing: piecewise-linear q_1^T x latent tracks sit above mass-conserving Top-K + Other posterior braids, Guard #1 computes retrospective 0.9 competition ranks (marking unresolved slots NEVER >= 0.9), and dragging doomed slot i* = 5 >= S = 4 proves bidirectional lookahead shifts committed slots — producing the exact continuous block handed to Mode D.',
    viewId: 'formation',
    scale: '3b',
    mode: 'A',
    sceneOptions: Object.freeze({
      zAxisMode: 'trajectory',
      commitStrideS: 4,
      formationSource: 'ExactMiniature',
      draggedSlotIndex: 5,
      dragDeltaZ: BEAT_18_A45_DRAG_DELTA,
      showParadigmCompare: false,
      topKBraids: 4,
    }),
    focusBadge: 'VIEW 4 FORMATION · GUARD #1 0.9 RANKS · A-45 DRAG',
    keyTakeaway:
      'Continuous Sigma never hard-freezes mid-window; View 4 generates the exact continuous candidate token block handed seamlessly into View 7 Mode D.',
    coordHint: '3B C1 · View 4 [3D] Formation · ExactMiniature · S=4, i*=5 -> View 7 handoff',
  }),
  Object.freeze({
    beatIndex: 18,
    beatNumber: 19,
    actId: 'act5_formation_moded',
    actNumber: 5,
    actTitle: ACT5_TITLE,
    title: 'View 4 -> View 7 Mode D FP64 M5 NELBO Handoff',
    subtitle: 'Scores exact View-4 candidate IDs at finite gamma_0 with exclusive SNR\'(t) & bipolar Delta_cross,l',
    narration:
      'Beat 19 hands the EXACT continuous candidate token IDs generated in View 4 directly into Native-2D View 7 (Paper-Only Mode D). Single-block M5 FP64 NELBO integrates L_prior + L_diff (exclusively invoking SNR\'(t)) + L_rec at the finite learned minimum-noise endpoint gamma_0 (sigma_0 > 0) and compares per-token variational density against untied Stream-1 causal NLL, exposing bipolar Delta_cross,l with no universal >= inequality.',
    viewId: 'mode_d',
    scale: '3b',
    mode: 'D',
    sceneOptions: Object.freeze({
      modeDScale: 'mini',
      modeDLCand: 8,
      modeDKappaFb: 2,
    }),
    focusBadge: 'V4 -> V7 HANDOFF · PAPER-ONLY FP64 M5 NELBO',
    keyTakeaway:
      'View 7 scores View 4\'s exact candidate token IDs via FP64 M5 NELBO at finite gamma_0 using Mode-D-exclusive SNR\'(t) and bipolar Delta_cross,l comparison.',
    coordHint: '3B C1 · View 7 [2D] Mode D · Exact V4 candidate IDs · Finite gamma_0',
    handoffFromView4: true,
  }),
  Object.freeze({
    beatIndex: 19,
    beatNumber: 20,
    actId: 'act5_formation_moded',
    actNumber: 5,
    actTitle: ACT5_TITLE,
    title: 'A-67 Linear 5-Mode Rooflines & T = 65,536 Spec Mirror',
    subtitle: 'Exact T_cross & 2*T_cross amortization thresholds with Mode B as the strict FLOP floor',
    narration:
      'Closing at full production context horizon T = 65,536, the A-67 Spec-Scale Mirror plots exact strictly linear 5-mode FLOP rooflines across Modes A, A\', B, C, and D for both 3B and 8B. Stream-1 causal Mode B forms the strict FLOP floor, while T_cross and 2*T_cross pinpoint the exact sequence lengths where attention-bound prefix reads amortize multi-step continuous diffusion and self-speculative verification.',
    viewId: 'mode_d',
    scale: '3b',
    mode: 'D',
    sceneOptions: Object.freeze({
      modeDScale: 'prod_65k',
      modeDLCand: 8,
      modeDKappaFb: 2,
    }),
    focusBadge: 'A-67 ROOFLINES · T <= 65,536 MIRROR · MODE B FLOOR',
    keyTakeaway:
      'All five Sigma modes follow strictly linear FLOP rooflines up to T = 65,536 with Mode B as the strict FLOP floor and closed-form T_cross / 2*T_cross crossovers.',
    coordHint: '3B/8B Spec Mirror · View 7 [2D] Mode D · T <= 65,536 · T_cross & 2*T_cross',
  }),
]);

// ============================================================================
// 3. PURE DETERMINISTIC HELPERS (DEEP CLONE, CLAMP, ACT LOOKUP, SCENE OPTIONS)
// ============================================================================

function clampBeatIndex(index: number): number {
  if (!Number.isFinite(index)) {
    return 0;
  }
  const truncated = Math.trunc(index);
  if (truncated < 0) return 0;
  if (truncated >= SIGMA_TOUR_TOTAL_BEATS) return SIGMA_TOUR_TOTAL_BEATS - 1;
  return truncated;
}

/**
 * Pure clean-room recursive deep clone preserving exact own properties, key ordering,
 * primitives, arrays, typed arrays, and nested plain objects without aliasing.
 */
function deepCloneSerializable<T>(value: T): T {
  if (value === null || typeof value !== 'object') {
    return value;
  }
  if (Array.isArray(value)) {
    return value.map((item) => deepCloneSerializable(item)) as unknown as T;
  }
  if (value instanceof Float32Array) {
    return Float32Array.from(value) as unknown as T;
  }
  if (value instanceof Float64Array) {
    return Float64Array.from(value) as unknown as T;
  }
  if (value instanceof Int32Array) {
    return Int32Array.from(value) as unknown as T;
  }
  const out: Record<string, unknown> = {};
  const record = value as Record<string, unknown>;
  const keys = Object.keys(record);
  for (let i = 0; i < keys.length; i += 1) {
    const key = keys[i]!;
    out[key] = deepCloneSerializable(record[key]);
  }
  return out as T;
}

function deepFreezeValue<T>(value: T): T {
  if (value === null || typeof value !== 'object') {
    return value;
  }
  if (ArrayBuffer.isView(value)) {
    return value;
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      deepFreezeValue(value[i]);
    }
    return Object.freeze(value);
  }
  const record = value as Record<string, unknown>;
  const keys = Object.keys(record);
  for (let i = 0; i < keys.length; i += 1) {
    deepFreezeValue(record[keys[i]!]);
  }
  return Object.freeze(value);
}

/** Look up the frozen act descriptor for any `SigmaTourActId`. */
export function getSigmaTourActDescriptor(actId: SigmaTourActId): SigmaTourActDescriptor {
  for (let i = 0; i < SIGMA_TOUR_ACTS.length; i += 1) {
    const act = SIGMA_TOUR_ACTS[i]!;
    if (act.id === actId) {
      return act;
    }
  }
  return SIGMA_TOUR_ACTS[0]!;
}

/** Look up a canonical beat specification by clamped index (`0..19`). */
export function getSigmaTourBeatSpec(index: number): SigmaTourBeatSpec {
  return SIGMA_GUIDED_TOUR_BEATS[clampBeatIndex(index)]!;
}

/**
 * Captures a complete serializable `SigmaFreeExploreRestoreState` snapshot from a live
 * `SigmaAppState` and `SigmaSession` (read-only: zero mutation to either argument).
 */
export function captureSigmaFreeExploreRestoreState(
  appState: SigmaAppState,
  session: SigmaSession,
): SigmaFreeExploreRestoreState {
  const branch = session.getBranch(appState.activeBranchId) ?? session.getActiveBranch();
  const snapshot: SigmaFreeExploreRestoreState = {
    activeView: appState.activeView,
    modelScale: appState.modelScale,
    mode: appState.mode,
    policy: deepCloneSerializable(appState.policy),
    activeBranchId: branch.branchId,
    kvMaterializedLen: branch.kvCache.materializedLen,
    committedLen: branch.committedTokens.length,
    windowIndex: branch.windowIndex,
    stepIndex: branch.stepIndex,
    representationStage: appState.representationStage,
    representationBasisMode: appState.representationBasisMode,
    representationShowA11: appState.representationShowA11,
    representationA68Reg: appState.representationA68Reg,
    steeringSubtab: appState.steeringSubtab,
    steeringW: appState.steeringW,
    steeringTau: appState.steeringTau,
    steeringSampler: appState.steeringSampler,
    formationAxis: appState.formationAxis,
    commitStrideS: appState.commitStrideS,
    formationSource: appState.formationSource,
    masksKind: appState.masksKind,
    masksLayerMode: appState.masksLayerMode,
    specKvBHistBytes: appState.specKvBHistBytes,
    modeDLCand: appState.modeDLCand,
    modeDKappaFb: appState.modeDKappaFb,
    modeDScale: appState.modeDScale,
    drawerOpen: appState.drawerOpen,
    drawerTab: appState.drawerTab,
  };
  return deepFreezeValue(snapshot);
}

/**
 * Allocates and initializes a completely isolated 3-branch `SigmaSession` dedicated exclusively
 * to the `A-76` Guided Tour (`tour_3b_mode_a`, `tour_8b_mode_a`, `tour_3b_mode_c`).
 * Uses shared read-only co-resident singleton weights and stays well inside `<= 12.00 MiB` RAM.
 */
function buildIsolatedTourSession(
  tourSeed: number,
  promptTokenIds: readonly number[],
): SigmaSession {
  const session = createSigmaSession({
    modelScale: '3b',
    mode: 'A',
    crnSeed: tourSeed,
    initialBranchId: TOUR_BRANCH_3B_MODE_A,
    initialLabel: 'Tour 3B Mode A',
    promptTokenIds,
  });

  // Fork 3B Mode C branch from clean prompt BEFORE stepping Mode A so Mode C starts on exact prompt prefix.
  session.forkBranch(TOUR_BRANCH_3B_MODE_A, 'Tour 3B Mode C', {
    branchId: TOUR_BRANCH_3B_MODE_C,
    modelScale: '3b',
    mode: 'C',
    crnSeed: deriveSigmaSeed(tourSeed, 'tour_3b_mode_c_branch'),
    activate: false,
  });

  // Fork 8B Mode A branch (34L C2 weights, cleanly prefilled with identical prompt).
  session.forkBranch(TOUR_BRANCH_3B_MODE_A, 'Tour 8B Mode A', {
    branchId: TOUR_BRANCH_8B_MODE_A,
    modelScale: '8b',
    mode: 'A',
    crnSeed: deriveSigmaSeed(tourSeed, 'tour_8b_mode_a_branch'),
    activate: false,
  });

  // Step Mode A on 3B with full blockSize=8, commitStride=8 so all 8 continuous block tokens are committed.
  session.stepModeA({
    branchId: TOUR_BRANCH_3B_MODE_A,
    numSteps: 4,
    blockSize: 8,
    commitStride: 8,
    guidanceScale: 2.0,
    scoreTemp: 0.75,
    sampler: 'U2_ddim',
    seed: deriveSigmaSeed(tourSeed, 'tour_3b_mode_a_step'),
  });

  // Step Mode A on 8B for Beat 3 (`3B <-> 8B` fixed-d_q/d_kv morph).
  session.stepModeA({
    branchId: TOUR_BRANCH_8B_MODE_A,
    numSteps: 4,
    blockSize: 8,
    commitStride: 8,
    guidanceScale: 2.0,
    scoreTemp: 0.75,
    sampler: 'U2_ddim',
    seed: deriveSigmaSeed(tourSeed, 'tour_8b_mode_a_step'),
  });

  // Step Mode C on 3B (Paper Schedule III-A + Pass-1 Q,V LoRA -> lazy k_pend = 1 shuttle).
  session.stepModeC({
    branchId: TOUR_BRANCH_3B_MODE_C,
    schedule: 'III-A',
    drafterMode: 'paper_lora',
    seed: deriveSigmaSeed(tourSeed, 'tour_3b_mode_c_step'),
  });

  session.setActiveBranch(TOUR_BRANCH_3B_MODE_A);
  return session;
}

function resolveBranchIdForBeat(beat: SigmaTourBeatSpec): string {
  if (beat.scale === '8b') {
    return TOUR_BRANCH_8B_MODE_A;
  }
  if (beat.mode === 'C' || beat.viewId === 'spec_kv') {
    return TOUR_BRANCH_3B_MODE_C;
  }
  return TOUR_BRANCH_3B_MODE_A;
}

/**
 * Extracts the exact generated continuous block candidate token IDs and decoded token strings
 * from the isolated tour session's 3B Mode A trace (the exact block displayed in View 4).
 */
function extractView4CandidateTokens(session: SigmaSession): {
  readonly ids: readonly number[];
  readonly tokens: readonly string[];
} {
  const branch = session.getBranch(TOUR_BRANCH_3B_MODE_A) ?? session.getActiveBranch();
  const trace = branch.lastModeATrace;
  let rawIds: ArrayLike<number>;
  if (trace !== undefined && trace.terminalReadout.argmaxTokenIds.length > 0) {
    rawIds = trace.terminalReadout.argmaxTokenIds;
  } else if (trace !== undefined && trace.committedTokenIds.length > 0) {
    rawIds = trace.committedTokenIds;
  } else {
    rawIds = branch.committedTokens;
  }

  const ids: number[] = [];
  const tokens: string[] = [];
  for (let i = 0; i < rawIds.length; i += 1) {
    const id = rawIds[i]!;
    ids.push(id);
    tokens.push(decodeSigmaToken(id));
  }
  return {
    ids: Object.freeze(ids),
    tokens: Object.freeze(tokens),
  };
}

function dispatchBeat3DScene(
  beat: SigmaTourBeatSpec,
  session: SigmaSession,
  branchId: string,
  sceneDispatcher: SigmaTourSceneDispatcher,
): SigmaSpatialScene {
  const opts = beat.sceneOptions;
  switch (beat.viewId) {
    case 'macro': {
      const macroOpts: Partial<SigmaMacroSceneOptions> = {
        branchId,
        ...(opts.focusLayerIndex !== undefined ? { focusLayerIndex: opts.focusLayerIndex } : {}),
        ...(opts.ablateLayerIndex !== undefined ? { ablateLayerIndex: opts.ablateLayerIndex } : {}),
        ...(opts.openingBeatMorph !== undefined ? { openingBeatMorph: opts.openingBeatMorph } : {}),
        ...(opts.showXRayPrecisionTint !== undefined
          ? { showXRayPrecisionTint: opts.showXRayPrecisionTint }
          : {}),
      };
      return sceneDispatcher('macro', session, macroOpts);
    }
    case 'representation': {
      const reprOpts: Partial<SigmaRepresentationSceneOptions> = {
        branchId,
        ...(opts.stage !== undefined ? { stage: opts.stage } : {}),
        ...(opts.unfoldT !== undefined ? { unfoldT: opts.unfoldT } : {}),
        ...(opts.basisMode !== undefined ? { basisMode: opts.basisMode } : {}),
        ...(opts.slotIndex !== undefined ? { slotIndex: opts.slotIndex } : {}),
        ...(opts.showA11Proof !== undefined ? { showA11Proof: opts.showA11Proof } : {}),
        ...(opts.a11ScaleC !== undefined ? { a11ScaleC: opts.a11ScaleC } : {}),
        ...(opts.progressiveK !== undefined ? { progressiveK: opts.progressiveK } : {}),
        ...(opts.a68RegKind !== undefined ? { a68RegKind: opts.a68RegKind } : {}),
        ...(opts.a68Steps !== undefined ? { a68Steps: opts.a68Steps } : {}),
        ...(opts.dragDeltaZ !== undefined ? { dragDeltaZ: Float64Array.from(opts.dragDeltaZ) } : {}),
      };
      return sceneDispatcher('representation', session, reprOpts);
    }
    case 'steering': {
      const steerOpts: Partial<SigmaSteeringSceneOptions> = {
        branchId,
        ...(opts.subtab !== undefined ? { subtab: opts.subtab } : {}),
        ...(opts.w !== undefined ? { w: opts.w } : {}),
        ...(opts.tau !== undefined ? { tau: opts.tau } : {}),
        ...(opts.wMax !== undefined ? { wMax: opts.wMax } : {}),
        ...(opts.tauMin !== undefined ? { tauMin: opts.tauMin } : {}),
        ...(opts.rClip !== undefined ? { rClip: opts.rClip } : {}),
        ...(opts.samplerKind !== undefined ? { samplerKind: opts.samplerKind } : {}),
        ...(opts.dmdVariant !== undefined ? { dmdVariant: opts.dmdVariant } : {}),
        ...(opts.slotIndex !== undefined ? { slotIndex: opts.slotIndex } : {}),
      };
      return sceneDispatcher('steering', session, steerOpts);
    }
    case 'formation': {
      const formOpts: Partial<SigmaFormationSceneOptions> = {
        branchId,
        ...(opts.zAxisMode !== undefined ? { zAxisMode: opts.zAxisMode } : {}),
        ...(opts.commitStrideS !== undefined ? { commitStrideS: opts.commitStrideS } : {}),
        ...(opts.formationSource !== undefined ? { source: opts.formationSource } : {}),
        ...(opts.draggedSlotIndex !== undefined ? { draggedSlotIndex: opts.draggedSlotIndex } : {}),
        ...(opts.dragDeltaZ !== undefined ? { dragDeltaZ: Float64Array.from(opts.dragDeltaZ) } : {}),
        ...(opts.showParadigmCompare !== undefined
          ? { showParadigmCompare: opts.showParadigmCompare }
          : {}),
        ...(opts.topKBraids !== undefined ? { topKBraids: opts.topKBraids } : {}),
      };
      return sceneDispatcher('formation', session, formOpts);
    }
    default:
      throw new RangeError(
        `Cannot dispatch 3D spatial scene for Native-2D view "${beat.viewId}".`,
      );
  }
}

function buildModeDCoord(
  branch: SigmaBranchState,
  session: SigmaSession,
  modeDResult: SigmaModeDResult,
): SigmaExecutionCoord {
  const weights = session.getWeightsForScale(branch.modelScale);
  return createExecutionCoord({
    modelScale: branch.modelScale,
    weightHash: weights.weightHash,
    mode: 'D',
    windowIndex: branch.windowIndex,
    stepIndex: branch.stepIndex,
    gamma: modeDResult.gamma0,
    streamBranch: 'C',
    committedLen: Math.max(branch.kvCache.committedLen, branch.kvCache.materializedLen),
    kvMaterializedLen: branch.kvCache.materializedLen,
    layerIndex: weights.config.numHiddenLayers,
    slotIndex: Math.max(0, modeDResult.candidateLen - 1),
    branchId: branch.branchId,
    trajectorySource: branch.trajectorySource,
  });
}

// ============================================================================
// 4. HEADLESS `createSigmaGuidedTour` FACTORY
// ============================================================================

/**
 * Creates the headless stateful controller for Sigma's 5-Act, 20-Beat `A-76` Guided Tour.
 *
 * Guarantees:
 *   - Allocates a dedicated isolated `SigmaSession` on `start()`, never touching external user sessions.
 *   - Deep-clones `freeExploreState` on `start()` and returns an exact deep clone on `exit()`.
 *   - Clamps beat navigation into `[0, 19]` across `goToBeat`, `nextBeat`, `prevBeat`, and `goToAct`.
 *   - Executes the live Beat 18 -> Beat 19 exact token-ID handoff into synchronous `FP64` `M5` Mode D NELBO.
 *   - Defers `Escape` when an interactive control/popover is focused (`'deferred'`), exiting otherwise (`'exited'`).
 */
export function createSigmaGuidedTour(
  options?: SigmaGuidedTourOptions,
): SigmaGuidedTourController {
  const sceneDispatcher: SigmaTourSceneDispatcher =
    options?.sceneDispatcher ?? buildSigmaSpatialScene;
  const tourSeed = (options?.seed ?? SIGMA_TOUR_SEED) >>> 0;
  const promptTokenIds: readonly number[] = Object.freeze(
    options?.promptTokenIds !== undefined && options.promptTokenIds.length > 0
      ? Array.from(options.promptTokenIds)
      : Array.from(SIGMA_TOUR_PROMPT_TOKENS),
  );
  const modeDKDiff = Math.max(2, Math.trunc(options?.modeDKDiff ?? DEFAULT_TOUR_MODE_D_K_DIFF));
  const modeDKRec = Math.max(1, Math.trunc(options?.modeDKRec ?? DEFAULT_TOUR_MODE_D_K_REC));
  const modeDKappaFb: 1 | 2 = options?.modeDKappaFb ?? DEFAULT_TOUR_MODE_D_KAPPA_FB;

  let active = false;
  let beatIndex = 0;
  let tourSession: SigmaSession | null = null;
  let handoffCandidateIds: readonly number[] | null = null;
  let handoffCandidateTokens: readonly string[] | null = null;
  let lastScene: SigmaSpatialScene | null = null;
  let lastModeDResult: SigmaModeDResultEx | null = null;
  let cachedModeDCandidateKey: string | null = null;
  let escapeDeferredCount = 0;
  let freeExploreSnapshot: SigmaFreeExploreRestoreState | null = null;
  let activeCoord: SigmaExecutionCoord | null = null;

  function buildRuntimeState(): SigmaTourRuntimeState {
    return Object.freeze({
      active,
      beatIndex,
      totalBeats: SIGMA_TOUR_TOTAL_BEATS,
      currentBeat: SIGMA_GUIDED_TOUR_BEATS[beatIndex]!,
      tourSession,
      handoffCandidateIds,
      handoffCandidateTokens,
      lastScene,
      lastModeDResult,
      escapeDeferredCount,
      freeExploreSnapshot,
      activeCoord,
    });
  }

  function ensureHandoffModeD(session: SigmaSession): SigmaModeDResultEx {
    if (handoffCandidateIds === null || handoffCandidateTokens === null) {
      const extracted = extractView4CandidateTokens(session);
      handoffCandidateIds = extracted.ids;
      handoffCandidateTokens = extracted.tokens;
    }

    const candidateKey = handoffCandidateIds.join(',');
    if (lastModeDResult !== null && cachedModeDCandidateKey === candidateKey) {
      return lastModeDResult;
    }

    const branch3bA = session.getBranch(TOUR_BRANCH_3B_MODE_A) ?? session.getActiveBranch();
    const weights3b = session.getWeightsForScale('3b');
    const result = runModeDSync({
      weights: weights3b,
      promptTokenIds,
      policy: branch3bA.policy,
      candidateTokenIds: Int32Array.from(handoffCandidateIds),
      kDiff: modeDKDiff,
      kRec: modeDKRec,
      kappaFb: modeDKappaFb,
      seed: deriveSigmaSeed(tourSeed, 'tour_beat19_mode_d_handoff'),
    });

    // Attach to isolated tour branch so View 7 2D renderers can inspect the live result directly
    // without mutating `branch3bA.mode` or `branch3bA.kvCache`.
    branch3bA.lastModeDResult = result;
    lastModeDResult = result;
    cachedModeDCandidateKey = candidateKey;
    return result;
  }

  function executeBeat(targetIndex: number): SigmaTourRuntimeState {
    if (!active || tourSession === null) {
      return start(undefined, targetIndex);
    }

    beatIndex = clampBeatIndex(targetIndex);
    const beat = SIGMA_GUIDED_TOUR_BEATS[beatIndex]!;
    const branchId = resolveBranchIdForBeat(beat);
    const branch = tourSession.setActiveBranch(branchId);

    if (isSigmaSpatial3DView(beat.viewId)) {
      const scene = dispatchBeat3DScene(beat, tourSession, branchId, sceneDispatcher);
      lastScene = scene;
      activeCoord = scene.coord;

      // Beat 18 (`index 17`, View 4 `formation`): capture exact generated continuous candidate block!
      if (beatIndex === 17) {
        const extracted = extractView4CandidateTokens(tourSession);
        handoffCandidateIds = extracted.ids;
        handoffCandidateTokens = extracted.tokens;
      }
    } else {
      // Native-2D instruments (Views 5, 6, 7): WebGL2 idle, 0 B atlas (`lastScene === null`).
      lastScene = null;

      if (beat.handoffFromView4 === true || beat.viewId === 'mode_d') {
        const modeDResult = ensureHandoffModeD(tourSession);
        activeCoord = buildModeDCoord(branch, tourSession, modeDResult);
      } else {
        activeCoord = branch.lastCoord;
      }
    }

    return buildRuntimeState();
  }

  function start(
    freeExploreState?: SigmaFreeExploreRestoreState,
    initialBeatIndex = 0,
  ): SigmaTourRuntimeState {
    freeExploreSnapshot =
      freeExploreState !== undefined
        ? deepFreezeValue(deepCloneSerializable(freeExploreState))
        : null;
    escapeDeferredCount = 0;
    handoffCandidateIds = null;
    handoffCandidateTokens = null;
    lastScene = null;
    lastModeDResult = null;
    cachedModeDCandidateKey = null;
    activeCoord = null;
    tourSession = buildIsolatedTourSession(tourSeed, promptTokenIds);
    active = true;
    return executeBeat(initialBeatIndex);
  }

  function exit(): SigmaFreeExploreRestoreState | null {
    if (!active) {
      return null;
    }
    const restored =
      freeExploreSnapshot !== null ? deepCloneSerializable(freeExploreSnapshot) : null;
    active = false;
    beatIndex = 0;
    tourSession = null;
    handoffCandidateIds = null;
    handoffCandidateTokens = null;
    lastScene = null;
    lastModeDResult = null;
    cachedModeDCandidateKey = null;
    freeExploreSnapshot = null;
    activeCoord = null;
    return restored;
  }

  function handleEscapeKey(isControlFocused: boolean): SigmaTourEscapeAction {
    if (!active) {
      return 'noop';
    }
    if (isControlFocused) {
      escapeDeferredCount += 1;
      return 'deferred';
    }
    exit();
    return 'exited';
  }

  return {
    start,
    goToBeat(index: number): SigmaTourRuntimeState {
      return executeBeat(index);
    },
    nextBeat(): SigmaTourRuntimeState {
      return executeBeat(beatIndex + 1);
    },
    prevBeat(): SigmaTourRuntimeState {
      return executeBeat(beatIndex - 1);
    },
    goToAct(actId: SigmaTourActId): SigmaTourRuntimeState {
      const act = getSigmaTourActDescriptor(actId);
      return executeBeat(act.firstBeatIndex);
    },
    handleEscapeKey,
    exit,
    getState(): SigmaTourRuntimeState {
      return buildRuntimeState();
    },
    getTourSession(): SigmaSession | null {
      return tourSession;
    },
    getBeatList(): readonly SigmaTourBeatSpec[] {
      return SIGMA_GUIDED_TOUR_BEATS;
    },
  };
}

// ============================================================================
// 5. HEADLESS APP-SHELL HOOK ADAPTER (`SigmaGuidedTourHook` IN `app/types.ts`)
// ============================================================================

function toAppTourActId(actId: SigmaTourActId): SigmaAppTourActId {
  return actId === 'act5_formation_moded' ? 'act5_formation_mode_d' : actId;
}

/** Builds a clean `Partial<SigmaAppState>` patch from a guided tour beat specification. */
export function buildSigmaAppStatePatchFromBeat(
  beat: SigmaTourBeatSpec,
): Partial<SigmaAppState> {
  const opts = beat.sceneOptions;
  return Object.freeze({
    activeView: beat.viewId,
    modelScale: beat.scale,
    mode: beat.mode,
    ...(opts.stage !== undefined ? { representationStage: opts.stage } : {}),
    ...(opts.basisMode !== undefined ? { representationBasisMode: opts.basisMode } : {}),
    ...(opts.showA11Proof !== undefined ? { representationShowA11: opts.showA11Proof } : {}),
    ...(opts.a68RegKind !== undefined ? { representationA68Reg: opts.a68RegKind } : {}),
    ...(opts.subtab !== undefined ? { steeringSubtab: opts.subtab } : {}),
    ...(opts.w !== undefined ? { steeringW: opts.w } : {}),
    ...(opts.tau !== undefined ? { steeringTau: opts.tau } : {}),
    ...(opts.samplerKind !== undefined ? { steeringSampler: opts.samplerKind } : {}),
    ...(opts.zAxisMode !== undefined ? { formationAxis: opts.zAxisMode } : {}),
    ...(opts.commitStrideS !== undefined ? { commitStrideS: opts.commitStrideS } : {}),
    ...(opts.formationSource !== undefined ? { formationSource: opts.formationSource } : {}),
    ...(opts.masksKind !== undefined ? { masksKind: opts.masksKind } : {}),
    ...(opts.masksLayerMode !== undefined ? { masksLayerMode: opts.masksLayerMode } : {}),
    ...(opts.specKvBHistBytes !== undefined ? { specKvBHistBytes: opts.specKvBHistBytes } : {}),
    ...(opts.modeDLCand !== undefined ? { modeDLCand: opts.modeDLCand } : {}),
    ...(opts.modeDKappaFb !== undefined ? { modeDKappaFb: opts.modeDKappaFb } : {}),
    ...(opts.modeDScale !== undefined ? { modeDScale: opts.modeDScale } : {}),
  });
}

function toBeatSnapshot(state: SigmaTourRuntimeState): SigmaTourBeatSnapshot {
  const beat = state.currentBeat;
  return Object.freeze({
    beatIndex: state.beatIndex,
    totalBeats: state.totalBeats,
    actId: toAppTourActId(beat.actId),
    actIndex: beat.actNumber - 1,
    title: beat.title,
    summary: beat.keyTakeaway,
    targetView: beat.viewId,
    coord: state.activeCoord,
    statePatch: buildSigmaAppStatePatchFromBeat(beat),
  });
}

export interface SigmaGuidedTourHookAdapterOptions {
  /** Captures the live Free-Explore restore snapshot when the app starts the tour. */
  readonly captureFreeExplore?: () => SigmaFreeExploreRestoreState;
  /** Applies the byte-for-byte restored Free-Explore snapshot when the tour exits. */
  readonly onRestoreFreeExplore?: (restored: SigmaFreeExploreRestoreState | null) => void;
  /** Returns `true` when an interactive control or popover currently owns `Escape`. */
  readonly isControlFocused?: () => boolean;
}

/**
 * Pure headless adapter exposing a `SigmaGuidedTourController` through `spatialApp.ts`'s
 * pluggable `SigmaGuidedTourHook` interface (`src/sigma/app/types.ts`).
 */
export function adaptSigmaGuidedTourToAppHook(
  controller: SigmaGuidedTourController,
  adapterOpts?: SigmaGuidedTourHookAdapterOptions,
): SigmaGuidedTourHook {
  return {
    start(beatIndex = 0): SigmaTourBeatSnapshot {
      const snapshot = adapterOpts?.captureFreeExplore?.();
      return toBeatSnapshot(controller.start(snapshot, beatIndex));
    },
    goToBeat(beatIndex: number): SigmaTourBeatSnapshot {
      return toBeatSnapshot(controller.goToBeat(beatIndex));
    },
    nextBeat(): SigmaTourBeatSnapshot {
      return toBeatSnapshot(controller.nextBeat());
    },
    prevBeat(): SigmaTourBeatSnapshot {
      return toBeatSnapshot(controller.prevBeat());
    },
    exit(): void {
      const restored = controller.exit();
      adapterOpts?.onRestoreFreeExplore?.(restored);
    },
    isActive(): boolean {
      return controller.getState().active;
    },
    getBeatIndex(): number {
      return controller.getState().beatIndex;
    },
    getBeatCount(): number {
      return SIGMA_TOUR_TOTAL_BEATS;
    },
    getCurrentBeat(): SigmaTourBeatSnapshot | null {
      const state = controller.getState();
      return state.active ? toBeatSnapshot(state) : null;
    },
    handleEscape(): boolean {
      const focused = adapterOpts?.isControlFocused?.() ?? false;
      if (focused) {
        return controller.handleEscapeKey(true) === 'deferred';
      }
      if (!controller.getState().active) {
        return false;
      }
      const restored = controller.exit();
      adapterOpts?.onRestoreFreeExplore?.(restored);
      return false;
    },
  };
}
