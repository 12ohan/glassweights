/**
 * Shared Headless Spatial Scene, Atlas, Picking, Camera & View Contracts
 * for NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`src/sigma/scene/types.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§9.2, §10.4, §11.1, §12, §13.3).
 *
 * Frozen SIGMA3 Step-0 contract shared across all 7 `Hybrid C+` views:
 *   - True-3D WebGL2 stages (`4` views, `448.00 KiB` total `RG32F` atlas <= `512.00 KiB`):
 *       View 1 `macro`          (`128x128` = `131,072 B`) — 26L/34L Focus-Stack Spine, L0 Weir & Layer-N_L Cap
 *       View 2 `representation` (`128x128` = `131,072 B`) — 3-Stage A-05 Readout -> Unfold -> 16D Sphere Morph
 *       View 3 `steering`       (`128x64`  =  `65,536 B`) — Reachable Affine Steering Cone, Siphon & CRN Samplers
 *       View 4 `formation`      (`128x128` = `131,072 B`) — Piecewise-Linear Spacetime, Z-Swap Stability & Braids
 *   - Native-2D instruments (`3` views, `0 B` atlas, WebGL2 idle at rest):
 *       View 5 `masks`          (`0 B`) — L-Shaped Dual-Stream Mask Atlas (`M1-M5`, `M3-alt`) & Commit Stride
 *       View 6 `spec_kv`        (`0 B`) — Mode C Draft-and-Verify Transaction, Pending Bonus Shuttle & KV Rail
 *       View 7 `mode_d`         (`0 B`) — Paper-Only FP64 Mode D NELBO Calorimeter & 5-Mode Rooflines (`T <= 65,536`)
 *
 * Locked Engineering & Scientific Guards:
 *   - 100% clean-room pure TypeScript — zero DOM, WebGL execution, Node built-ins, or ambient RNG.
 *   - Zero edits to `src/render/*`, `src/shared/*`, or `src/scene/*`; strictly allowed shared imports only.
 *   - Zero sibling-app imports (`twotower`, `diffusion`, `uni`, `dory`) and zero `sheetInspector.ts` imports.
 *   - Every causal/masked score sheet (`sheetKind in {1, 2}`) requires a live `RG32F` `G`-channel mask (`G in {0, 1}`).
 *   - Zero forbidden literal tokens in any landmark, badge, callout, plaque, disclosure, tooltip, or pick string.
 */

import type { GlassManifold, StudioFloor } from '../../render/glassPasses';
import type { AABB } from '../../render/camera';
import type { PickBox, PickHit } from '../../render/pick';
import type {
  DimensionCaliper,
  LandmarkAnchor,
  Vec3,
} from '../../render/primitives';
import type { Rg32fValueAtlas } from '../../scene/atlasPacker';
import type { ActiveSheetCellGrid, CellPopoverSpec } from '../../shared/overlayLayout';
import type { SigmaIsolatedMaskedParadigmReference } from '../archReadouts';
import type { SigmaA68RegKind } from '../fixtures';
import type { SigmaModeDDrawDrilldownResult } from '../modeD';
import type { SigmaSession } from '../session';
import type {
  SigmaBasisMode,
  SigmaCoplanarDisk2D,
  SigmaDmdVariant,
  SigmaDualPathDragPreview,
  SigmaExecutionCoord,
  SigmaExecutionPolicy,
  SigmaLayerNLOperatorRow,
  SigmaLedgerId,
  SigmaMaskKind,
  SigmaMode,
  SigmaModelScale,
  SigmaProgressiveAccumResult,
  SigmaProjectionBasis3D,
  SigmaSamplerKind,
  SigmaScalingCurvePoint,
  SigmaSignFlipStatus,
  SigmaStabilizationEntry,
  SigmaSteeringConeGeometry,
  SigmaSteeringRank,
  SigmaStreamBranch,
  SigmaTimeGridKind,
  SigmaTrajectorySource,
} from '../types';

// ============================================================================
// 1. HYBRID C+ 7-VIEW ROSTER & RG32F ATLAS BUDGET CONSTANTS
// ============================================================================

/** The 4 True-3D WebGL2 spatial views in Sigma's `Hybrid C+` architecture. */
export type SigmaSpatial3DViewId =
  | 'macro'
  | 'representation'
  | 'steering'
  | 'formation';

/** The 3 Native-2D `<svg>`/`<canvas>` instrument views (`0 B` atlas, WebGL2 idle). */
export type SigmaNative2DViewId = 'masks' | 'spec_kv' | 'mode_d';

/** Unified 7-view identifier union across all `Hybrid C+` views. */
export type SigmaViewId = SigmaSpatial3DViewId | SigmaNative2DViewId;

/** Ordered frozen list of the 4 True-3D spatial view IDs. */
export const SIGMA_SPATIAL_3D_VIEW_IDS: readonly SigmaSpatial3DViewId[] = Object.freeze([
  'macro',
  'representation',
  'steering',
  'formation',
]);

/** Ordered frozen list of the 3 Native-2D instrument view IDs. */
export const SIGMA_NATIVE_2D_VIEW_IDS: readonly SigmaNative2DViewId[] = Object.freeze([
  'masks',
  'spec_kv',
  'mode_d',
]);

/** Byte size of one WebGL2 `RG32F` texel (`R = Float32 value`, `G = Float32 mask flag`). */
export const SIGMA_RG32F_BYTES_PER_TEXEL = 8 as const;

/** Hard total `RG32F` value-atlas ceiling across all Sigma views (`512.00 KiB`). */
export const SIGMA_MAX_TOTAL_ATLAS_BYTES = 524_288 as const;

/** Exact allocated 4-view `RG32F` atlas total (`128 + 128 + 64 + 128 = 448.00 KiB <= 512.00 KiB`). */
export const SIGMA_EXPECTED_4VIEW_ATLAS_BYTES = 458_752 as const;

/** Maximum primary top-level controls allowed per view (`Audit §11.1`, `§13.3`). */
export const SIGMA_MAX_PRIMARY_CONTROLS_PER_VIEW = 3 as const;

/** Descriptor contract for each of the 7 `Hybrid C+` views. */
export interface SigmaViewDescriptor {
  readonly id: SigmaViewId;
  readonly viewNumber: 1 | 2 | 3 | 4 | 5 | 6 | 7;
  readonly kind: '3d' | '2d';
  readonly label: string;
  readonly shortLabel: string;
  readonly description: string;
  readonly atlasWidth: number;
  readonly atlasHeight: number;
  /** Allocated `RG32F` byte budget (`atlasWidth * atlasHeight * 8`; `0` for Native-2D views). */
  readonly atlasBudgetBytes: number;
  readonly defaultCameraAzimuthDeg: number;
  readonly defaultCameraElevationDeg: number;
  /** Strictly `<= 3` primary top-level controls (`Audit §11.1`). */
  readonly primaryControls: readonly string[];
}

/**
 * Frozen 7-element `Hybrid C+` view roster (`4` True-3D + `3` Native-2D).
 * Total 4-view `RG32F` atlas allocation = `131,072 + 131,072 + 65,536 + 131,072 = 458,752 B` (`448.00 KiB`).
 */
export const SIGMA_VIEW_DESCRIPTORS: readonly SigmaViewDescriptor[] = Object.freeze([
  Object.freeze({
    id: 'macro',
    viewNumber: 1,
    kind: '3d',
    label: 'Macro Architecture',
    shortLabel: 'Macro',
    description:
      'Weight-tied 26L/34L Focus-Stack spine (L0, L*, L_{N-1}, L_N expanded with pleated middle), Layer-0 z_var + FP32->BF16 Cast Weir (0 AdaLN), fixed-d_q/d_kv 3B<->8B morph, emerald e_fb and oxide z_s feedback loops, detachable violet U quarantine lane, Layer-N_L Pruned Cap with Live Zero-Out Ablation, and dual-scale <1% aux strip.',
    atlasWidth: 128,
    atlasHeight: 128,
    atlasBudgetBytes: 131_072,
    defaultCameraAzimuthDeg: -30,
    defaultCameraElevationDeg: 24,
    primaryControls: Object.freeze([
      'Scale (3B | 8B)',
      "Mode (A | A' | B | C | D)",
      'Layer-N_L (Pruned | HF Eager)',
    ]),
  }),
  Object.freeze({
    id: 'representation',
    viewNumber: 2,
    kind: '3d',
    label: 'Representation & 16D Sphere',
    shortLabel: 'Repr 16D',
    description:
      'Single-canvas 3-stage A-05 morph: Stage 1 Readout (exploded d->V->d_e hourglass, default-ON FP32 Op-LogitPost upstream of Terminal MAP Bypass Shutter, A-11 scaling-homogeneity curve, A-12 progressive accumulation + tail closure), Stage 2 Unfold (1x16 RG32F vector-to-point morph + live rho_3(x) beside 18.75% isotropic ref), Stage 3 Geometry (3-Zone Concentric Hypersphere with honest interior B^3 anchors, zero radial S^2 re-norm, A-06 dual-path drag, and A-68 tangent-retracted repulsion).',
    atlasWidth: 128,
    atlasHeight: 128,
    atlasBudgetBytes: 131_072,
    defaultCameraAzimuthDeg: -26,
    defaultCameraElevationDeg: 26,
    primaryControls: Object.freeze([
      'Stage (Readout | Unfold | Geometry)',
      'Output Prior (ON | OFF)',
      'Basis / Reg (Traj | Steer | SVD)',
    ]),
  }),
  Object.freeze({
    id: 'steering',
    viewNumber: 3,
    kind: '3d',
    label: 'Steering & Samplers',
    shortLabel: 'Steering',
    description:
      '4-subtab editorial lab (CFG | Score Temp | Self-Cond | Sampler): Reachable Affine Steering Cone rooted at e_c in B^16 clipped at R_clip=2.5, emerald unsteered e_fb<-e_c siphon, A-15 3-plate RG32F assembly, paired A-16 2D coplanar section disk with Guard #5 rank 2|1|0 gate, CRN U1/U2/U3 3D sampler tracks, and U1/U2 dual sign-flip threshold status.',
    atlasWidth: 128,
    atlasHeight: 64,
    atlasBudgetBytes: 65_536,
    defaultCameraAzimuthDeg: -24,
    defaultCameraElevationDeg: 28,
    primaryControls: Object.freeze([
      'Subtab (CFG | ST | SC | Sampler)',
      'w (CFG)',
      'tau (Score Temp)',
    ]),
  }),
  Object.freeze({
    id: 'formation',
    viewNumber: 4,
    kind: '3d',
    label: 'Formation & Braids',
    shortLabel: 'Formation',
    description:
      'Orthonormal 3D spacetime fabric with piecewise-linear latent tracks (U1/U2) and jump stems (U3), true Z-data-buffer swap between q_1^T x Trajectory and ||e_c||_2 Stability, non-freezing Top-K posterior braids + mass-conserving Other ribbon, post-hoc p>=0.9 stabilization rank (lowest-rank ties + NEVER >= 0.9), Commit-Stride Guillotine with A-45 doomed trailing-slot lookahead drag, quarantined A-77 Analytic Posterior toggle, and isolated A-44 3-Paradigm Comparator.',
    atlasWidth: 128,
    atlasHeight: 128,
    atlasBudgetBytes: 131_072,
    defaultCameraAzimuthDeg: -28,
    defaultCameraElevationDeg: 25,
    primaryControls: Object.freeze([
      'Axis (Trajectory | Stability)',
      'Commit Stride S',
      'Source (Exact Mini | A-77 Analytic)',
    ]),
  }),
  Object.freeze({
    id: 'masks',
    viewNumber: 5,
    kind: '2d',
    label: 'Masks & Stride',
    shortLabel: 'Masks',
    description:
      'Native-2D L-shaped (Active Query x Key) Dual-Stream Mask Atlas covering M1-M5 and M3-alt, Layer-N_L clean-row blackout, A-29 predicate inspector, A-30 M3<->M3-alt 1x prefix-conservation toggle, and A-46 L\'-slot commit-stride multi-window lifecycle ribbon (WebGL2 idle).',
    atlasWidth: 0,
    atlasHeight: 0,
    atlasBudgetBytes: 0,
    defaultCameraAzimuthDeg: 0,
    defaultCameraElevationDeg: 0,
    primaryControls: Object.freeze([
      'Mask (M1-M5 | M3-alt)',
      'Layer (L* | L_N Pruned)',
      'Stride S',
    ]),
  }),
  Object.freeze({
    id: 'spec_kv',
    viewNumber: 6,
    kind: '2d',
    label: 'Spec & KV',
    shortLabel: 'Spec & KV',
    description:
      'Native-2D Mode C Draft-and-Verify Transaction Inspector: bounded 24-entry KV tail rail + 17-bit discrete Return Valve, ochre Pending Bonus Shuttle (lazy k_pend=1 vs HF eager k_pend=0), diagonal +1 prediction arcs, draggable A-54 mismatch scissor (+a retain / L\'-a evict, AL vs mu), Paper Pass-1 Q,V LoRA vs HF Zero-LoRA badge, Schedule III-A<->III-B parity odometer, and O(T) vs O(L\') byte-ratio bar (WebGL2 idle).',
    atlasWidth: 0,
    atlasHeight: 0,
    atlasBudgetBytes: 0,
    defaultCameraAzimuthDeg: 0,
    defaultCameraElevationDeg: 0,
    primaryControls: Object.freeze([
      'Schedule (III-A | III-B / HF)',
      'Drafter (Paper LoRA | HF Zero-LoRA)',
      'Scissor a',
    ]),
  }),
  Object.freeze({
    id: 'mode_d',
    viewNumber: 7,
    kind: '2d',
    label: 'Mode D & Rooflines',
    shortLabel: 'Mode D',
    description:
      'Native-2D Paper-only cooperative 4L-chunk FP64 Mode D NELBO Calorimeter (K_diff=128 + K_rec=8 at finite learned gamma_0, exclusive SNR\'(t) beacon, Draw-Order Shuffle, i.i.d. diagnostic approximation Welford SE + replicate SE), A-58 non-inequality dual-density comparator vs untied Stream-1 causal NLL with bipolar Delta_cross strip, A-59 candidate ranker, and A-67 linear 5-mode rooflines with T <= 65,536 Spec-Scale Mirror (WebGL2 idle).',
    atlasWidth: 0,
    atlasHeight: 0,
    atlasBudgetBytes: 0,
    defaultCameraAzimuthDeg: 0,
    defaultCameraElevationDeg: 0,
    primaryControls: Object.freeze([
      'Candidate (L_cand)',
      'SC Passes (kappa_fb = 2 | 1)',
      'Scale (Mini | Prod 65k Mirror)',
    ]),
  }),
]);

/** Type guard returning true iff `viewId` is one of the 4 True-3D WebGL2 spatial views. */
export function isSigmaSpatial3DView(viewId: SigmaViewId): viewId is SigmaSpatial3DViewId {
  return (
    viewId === 'macro' ||
    viewId === 'representation' ||
    viewId === 'steering' ||
    viewId === 'formation'
  );
}

/** Type guard returning true iff `viewId` is one of the 3 Native-2D instrument views. */
export function isSigmaNative2DView(viewId: SigmaViewId): viewId is SigmaNative2DViewId {
  return viewId === 'masks' || viewId === 'spec_kv' || viewId === 'mode_d';
}

/** Retrieve the frozen `SigmaViewDescriptor` for any of the 7 `Hybrid C+` views. */
export function getSigmaViewDescriptor(viewId: SigmaViewId): SigmaViewDescriptor {
  for (let i = 0; i < SIGMA_VIEW_DESCRIPTORS.length; i++) {
    const desc = SIGMA_VIEW_DESCRIPTORS[i];
    if (desc.id === viewId) {
      return desc;
    }
  }
  return SIGMA_VIEW_DESCRIPTORS[0];
}

// ============================================================================
// 2. AUTHORITATIVE EDITORIAL PLAQUES & SCIENTIFIC DISCLOSURE CONSTANTS
// ============================================================================

/** Mandatory View 2 RMS projected radius disclosure (`Audit §4.1, §12`). */
export const SIGMA_RMS_PROJECTED_RADIUS_LABEL =
  'RMS projected radius sqrt(3/16) = 0.4330 — NOT arithmetic mean' as const;

/** Mandatory View 3 Reachable Affine Steering Cone plaque (`Audit §4.4, §12`). */
export const SIGMA_STEERING_CONE_LABEL =
  'Reachable Affine Steering Cone rooted at e_c in B^16' as const;

/** Mandatory `A-77` Analytic Coupled-Factor Posterior quarantine plaque (`Audit §7.2, §12`). */
export const SIGMA_A77_QUARANTINE_PLAQUE =
  'ANALYTIC REFERENCE DENOISER — NOT A SIGMA TRANSFORMER FORWARD PASS' as const;

/** Mandatory View 7 Mode D Paper-only plaque (`S16`, `Audit §8.2, §11.1`). */
export const SIGMA_MODE_D_PAPER_ONLY_PLAQUE =
  'PAPER-ONLY (ABSENT IN HF modeling_nemotron_labs_sigma.py)' as const;

/** Mandatory dual-scale & dual-Aux-denominator disclosure (`Guard #4`, `Audit §3.3, §10.3`). */
export const SIGMA_DUAL_SCALE_DISCLOSURE =
  'FullDepth-Narrow Mini: C1 26L d=24 (Aux 3.05% whole / 25.87% vocab+aux), C2 34L d=32 (Aux 1.48% whole / 22.66% vocab+aux) · Prod Spec: 3B 26L d=3072 (Aux 0.056% whole / 0.198% vocab+aux), 8B 34L d=4096 (Aux 0.028% whole / 0.154% vocab+aux)' as const;

/** Authoritative light editorial drafting-table canvas background (`Audit §5.6, §11.1, §13.3`). */
export const SIGMA_LIGHT_EDITORIAL_BG = '#F7F8FA' as const;

/** Additional locked editorial disclosure plaques shared across 3D scenes and overlays. */
export const SIGMA_ZERO_S2_RENORM_PLAQUE =
  'Linear FP64 Q_3 projection into B^3 — ZERO radial S^2 re-normalization; live rho_3(x) beside 18.75% isotropic ref' as const;

export const SIGMA_PIECEWISE_LINEAR_PLAQUE =
  'Piecewise-linear latent tracks (U1/U2) and jump stems (U3) — ZERO cubic splines; Stability swaps Z data buffer' as const;

export const SIGMA_NO_ADALN_PLAQUE =
  'Layer-0-Only FP32 -> BF16 Cast Weir (0 AdaLN in Layers 1..N_L)' as const;

export const SIGMA_STABILIZATION_NEVER_BADGE = 'NEVER >= 0.9' as const;

// ============================================================================
// 3. CAMERA, PICKING, ATLAS AUDIT, PROVENANCE & 5-PASS SCENE CONTRACTS
// ============================================================================

/** Perspective camera preset returned by every 3D scene builder. */
export interface SigmaCameraPreset {
  readonly azimuthDeg: number;
  readonly elevationDeg: number;
  readonly distanceScale: number;
  readonly targetOffset?: Vec3;
  readonly bounds: AABB;
}

/** Semantic interactive object roles pickable across all 4 True-3D Sigma views. */
export type SigmaPickRole =
  | 'spine_layer'
  | 'layer0_weir'
  | 'layer_nl_cap'
  | 'u_quarantine_lane'
  | 'feedback_loop'
  | 'aux_strip'
  | 'kv_slab'
  | 'readout_head'
  | 'logit_post'
  | 'prob_spike'
  | 'map_shutter'
  | 'a11_curve'
  | 'a12_accum'
  | 'unfold_vector'
  | 'sphere_anchor'
  | 'sphere_ec'
  | 'sphere_zt'
  | 'repulsion_arrow'
  | 'steering_cone'
  | 'steering_plate'
  | 'sampler_track'
  | 'formation_track'
  | 'braid_ribbon'
  | 'stride_guillotine'
  | 'paradigm_strip';

/** Single formatted key-value metric row shown in pick tooltips and summary bars. */
export interface SigmaPickMetric {
  readonly label: string;
  readonly value: string;
}

/**
 * Full Sigma semantic identity decoded from a shared `PickHit` with ZERO edits
 * to `src/render/pick.ts` (`Audit §9.2 #2`).
 */
export interface SigmaPickIdentity {
  readonly viewId: SigmaSpatial3DViewId;
  readonly role: SigmaPickRole;
  readonly layerIndex: number | null;
  readonly slotIndex: number | null;
  readonly streamBranch: SigmaStreamBranch | null;
  readonly tokenIndex: number | null;
  readonly stepIndex: number | null;
  readonly semanticTag: string;
  readonly title: string;
  readonly summary: string;
  readonly metrics: readonly SigmaPickMetric[];
  readonly badge?: string;
  readonly partId?: string;
  readonly row?: number | null;
  readonly col?: number | null;
  readonly worldPoint?: Vec3;
  readonly popover?: CellPopoverSpec;
  readonly cellGrid?: ActiveSheetCellGrid;
}

/**
 * Pick metadata stored in `SigmaSpatialScene.pickMetaByPartId` keyed by `partId`,
 * pairing semantic provenance with optional floating cell popovers and on-cell grids.
 */
export interface SigmaPickBoxMeta {
  readonly partId: string;
  readonly viewId: SigmaSpatial3DViewId;
  readonly role: SigmaPickRole;
  readonly layerIndex: number | null;
  readonly slotIndex: number | null;
  readonly streamBranch: SigmaStreamBranch | null;
  readonly tokenIndex: number | null;
  readonly stepIndex: number | null;
  readonly semanticTag: string;
  readonly title: string;
  readonly summary: string;
  readonly metrics: readonly SigmaPickMetric[];
  readonly badge?: string;
  readonly popover?: CellPopoverSpec;
  readonly cellGrid?: ActiveSheetCellGrid;
}

/** Typed input for encoding Sigma coordinates onto a frozen `PickBox` (`provenance.ts`). */
export interface SigmaPickEncodeInput {
  readonly viewId: SigmaSpatial3DViewId;
  readonly role: SigmaPickRole;
  readonly partId: string;
  readonly bayId?: number;
  readonly layerIndex?: number | null;
  readonly slotIndex?: number | null;
  readonly streamBranch?: SigmaStreamBranch | null;
  readonly tokenIndex?: number | null;
  readonly stepIndex?: number | null;
  readonly headIndex?: number | null;
  readonly kvHeadIndex?: 0 | 1 | null;
  readonly gridCols?: number;
  readonly gridRows?: number;
  readonly tensorKey?: string;
  readonly weightHash?: string;
  readonly trajectorySource?: SigmaTrajectorySource;
  readonly extraTags?: Readonly<Record<string, string | number | boolean>>;
}

/** Signature for decoding a shared WebGL2 raycast `PickHit` into a `SigmaPickIdentity`. */
export type SigmaPickDecoder = (
  hit: PickHit,
  scene: SigmaSpatialScene,
) => SigmaPickIdentity | null;

/** Packed rectangular region inside a view's `RG32F` value atlas. */
export interface SigmaAtlasRegionBox {
  readonly id: string;
  readonly x0: number;
  readonly y0: number;
  readonly cols: number;
  readonly rows: number;
  /** `0` = diverging signed palette, `1` = positive/probability `[0..1]` palette. */
  readonly mode: 0 | 1;
  /** True when the region backs a `sheetKind in {1, 2}` masked/score sheet with binary `G in {0, 1}`. */
  readonly isMaskedSheet: boolean;
  readonly layerIndex?: number;
  readonly slotIndex?: number;
}

/** Machine-verifiable layout, overlap, bounds & mask-channel audit for an `RG32F` atlas. */
export interface SigmaAtlasLayoutAudit {
  readonly width: number;
  readonly height: number;
  readonly byteLength: number;
  readonly texelCount: number;
  readonly occupiedTexels: number;
  /** Ratio `occupiedTexels / texelCount` in `[0, 1]`. */
  readonly utilization: number;
  readonly overlapCount: number;
  readonly outOfBoundsCount: number;
  /** Count of texels whose `G` channel is neither `0.0` nor `1.0` (or non-finite). */
  readonly invalidMaskChannelCount: number;
  readonly regions: readonly SigmaAtlasRegionBox[];
  readonly overlapPairs?: readonly (readonly [string, string])[];
  readonly outOfBoundsRegionIds?: readonly string[];
}

/** Epistemic / execution provenance pill tone matching the Sigma editorial palette. */
export type SigmaProvenanceBadgeTone =
  | 'canonical'
  | 'derived'
  | 'impl_diff'
  | 'lawful_probe'
  | 'fault_lab'
  | 'readonly';

/** Provenance badge surfaced in the view header and inspector strip. */
export interface SigmaProvenanceBadge {
  readonly id: string;
  readonly label: string;
  readonly tone: SigmaProvenanceBadgeTone;
  readonly detail?: string;
  readonly ledgerId?: SigmaLedgerId;
}

/** Concise top-strip summary metric returned by each 3D scene builder. */
export interface SigmaSummaryMetric {
  readonly label: string;
  readonly value: string;
  readonly tone?: string;
}

/** Per-sheet audit metadata verifying live `RG32F` mask binding on every `sheetKind in {1, 2}` plate (`Audit §9.2 #1`). */
export interface SigmaSheetMaskAuditEntry {
  readonly sheetIndex: number;
  readonly sheetKind: number;
  readonly hasLiveTexRect: boolean;
  readonly regionId: string;
}

/** Depth-sorted translucent triangle mesh buffers ready for `FlatFlowRibbonsPass.upload(vertices, indices)`. */
export interface SigmaTranslucentFlowMesh {
  readonly vertices: Float32Array;
  readonly indices: Uint32Array;
}

// ============================================================================
// 4. VIEW-SPECIFIC TELEMETRY CONTRACTS (VIEWS 1-4 DISCRIMINATED UNION)
// ============================================================================

/** View 1 (`macro`) Live Layer-N_L Zero-Out Ablation (`A-25`) telemetry. */
export interface SigmaMacroAblationReadout {
  /** 1-indexed physical layer ablated (`1..N_L`), or `null` when ablation is inactive. */
  readonly ablatedLayerIndex: number | null;
  /** True iff ablating Ops 4..10 is strictly lossless (`ablatedLayerIndex === N_L` on clean `M4`/`M1` rows). */
  readonly isLosslessLayerNL: boolean;
  /** Max absolute delta on noisy-block readout logits/expectations (`0` when lossless). */
  readonly maxOutputDelta: number;
  /** Max absolute delta on persistent KV cache slabs (`0` when lossless). */
  readonly maxKvDelta: number;
  /** Exact dead dense compute fraction at Layer `N_L` (`35/37 = 0.9459...` 3B; `25/26 = 0.9615...` 8B). */
  readonly deadDenseFraction: number;
  readonly operatorRows: readonly SigmaLayerNLOperatorRow[];
  readonly statusLabel: string;
}

/** View 1 (`macro`) `< 1%` Aux strip dual-scale & dual-denominator disclosure telemetry (`A-21`, Guard #4). */
export interface SigmaMacroAuxStripMetrics {
  readonly prodAuxWholePct: number;
  readonly prodAuxVocabPlusAuxPct: number;
  readonly miniAuxWholePct: number;
  readonly miniAuxVocabPlusAuxPct: number;
  readonly prodDiffusionHeadWholePct: number;
  readonly dualScaleDisclosure: typeof SIGMA_DUAL_SCALE_DISCLOSURE;
}

/** View 1 (`macro`) analytical telemetry payload. */
export interface MacroViewTelemetry {
  readonly kind: 'macro';
  readonly scale: SigmaModelScale;
  readonly mode: SigmaMode;
  readonly numLayers: 26 | 34;
  readonly hiddenSizeMini: 24 | 32;
  readonly hiddenSizeProd: 3072 | 4096;
  readonly qProjDimMini: 32;
  readonly kvProjDimMini: 8;
  readonly qProjDimProd: 4096;
  readonly kvProjDimProd: 1024;
  /** Always `0` — Sigma injects time/latent conditioning strictly at Layer 0 (zero per-layer AdaLN). */
  readonly adaLnLayers: 0;
  readonly focusLayerIndex: number;
  readonly expandedLayerIndices: readonly number[];
  readonly pleatedLayerCount: number;
  readonly openingBeatMorph: number;
  readonly showUQuarantineLane: boolean;
  readonly showFeedbackLoops: boolean;
  readonly pruneLayerNL: boolean;
  readonly showXRayPrecisionTint: boolean;
  readonly activeMaskKind: SigmaMaskKind;
  readonly committedLen: number;
  readonly kvMaterializedLen: number;
  readonly layer0ZVar: number;
  readonly layer0Gamma: number;
  readonly perLayerResidualNorms: readonly number[];
  readonly ablation: SigmaMacroAblationReadout;
  readonly auxStrip: SigmaMacroAuxStripMetrics;
  readonly policy: SigmaExecutionPolicy;
}

/** View 2 (`representation`) 3-stage `A-05` single-canvas morph stage. */
export type SigmaRepresentationStage = 'readout' | 'unfold' | 'geometry';

/** Single 16D vector linearly projected via `FP64` `Q_3` into `R^3` with live retained energy `rho_3(x)`. */
export interface SigmaProjectedVectorReadout {
  readonly id: string;
  readonly label: string;
  readonly zone: 'ambient_r16' | 'unit_sphere_s15' | 'expectation_ball_b16';
  /** Strictly linear `Q_3^T x` coordinate — ZERO radial `S^2` re-normalization! */
  readonly projected3D: Vec3;
  readonly exact16dNorm: number;
  readonly projected3dNorm: number;
  /** Live per-vector retained energy `rho_3(x) = ||Q_3^T x||^2 / ||x||^2 in [0, 1]`. */
  readonly retainedEnergyRho3: number;
  readonly tokenId?: number;
  readonly prob?: number;
}

/** Summary telemetry for View 2 `A-68` tangent-projected repulsion with unit-sphere retraction. */
export interface SigmaRepresentationA68Summary {
  readonly regKind: SigmaA68RegKind;
  readonly steps: number;
  readonly maxUnitNormError: number;
  readonly effectiveRank: number;
  readonly minPairwiseDist: number;
  readonly meanPairwiseCosine: number;
}

/** View 2 (`representation`) analytical telemetry payload. */
export interface RepresentationViewTelemetry {
  readonly kind: 'representation';
  readonly stage: SigmaRepresentationStage;
  /** Continuous `A-05` morph parameter in `[0, 1]` (`0` = Readout, `0.5` = Unfold, `1` = Geometry). */
  readonly unfoldT: number;
  readonly slotIndex: number;
  readonly gamma: number;
  readonly alpha: number;
  readonly sigma: number;
  readonly outputPriorEnabled: boolean;
  readonly terminalMapBypassed: boolean;
  readonly basis: SigmaProjectionBasis3D;
  /** Isotropic 16D -> 3D reference energy `3 / 16 = 0.1875` (`18.75%`). */
  readonly isotropicRho3Ref: number;
  readonly rmsProjectedRadiusLabel: typeof SIGMA_RMS_PROJECTED_RADIUS_LABEL;
  /** Certifies zero projected unit-sphere anchors were radially re-normalized onto `S^2`. */
  readonly zeroRadialS2Renorm: true;
  readonly topKFocus: number;
  readonly argmaxTokenId: number;
  readonly argmaxTokenText: string;
  readonly argmaxProb: number;
  readonly entropyNats: number;
  readonly headLogitNorm: number;
  readonly priorLogitNorm: number;
  readonly expectedEmbed16dNorm: number;
  readonly zt16dNorm: number;
  readonly ecRetainedEnergyRho3: number;
  readonly ztRetainedEnergyRho3: number;
  readonly projectedAnchors: readonly SigmaProjectedVectorReadout[];
  readonly projectedEc: SigmaProjectedVectorReadout;
  readonly projectedZt: SigmaProjectedVectorReadout;
  readonly a11Enabled: boolean;
  readonly a11ScaleC: number;
  readonly a11Curve: readonly SigmaScalingCurvePoint[];
  readonly progressiveAccum: SigmaProgressiveAccumResult;
  readonly dragPreview: SigmaDualPathDragPreview | null;
  readonly a68Summary: SigmaRepresentationA68Summary | null;
}

/** View 3 (`steering`) 4-subtab editorial lab mode. */
export type SigmaSteeringSubtab = 'cfg' | 'score_temp' | 'self_cond' | 'sampler';

/** Single CRN sampler trajectory track (`U1` DDPM / `U2` DDIM / `U3` Phased DMD) in View 3. */
export interface SigmaSamplerTrackSummary {
  readonly sampler: SigmaSamplerKind;
  readonly label: string;
  readonly dmdVariant: SigmaDmdVariant | null;
  readonly stepCount: number;
  readonly points3D: readonly Vec3[];
  readonly stepGammas: readonly number[];
  readonly signFlip: SigmaSignFlipStatus;
  readonly finalZtNorm: number;
  readonly hasSignFlipStep: boolean;
}

/** View 3 (`steering`) analytical telemetry payload. */
export interface SteeringViewTelemetry {
  readonly kind: 'steering';
  readonly subtab: SigmaSteeringSubtab;
  readonly slotIndex: number;
  readonly guidanceScale: number;
  readonly scoreTemp: number;
  readonly wMax: number;
  readonly tauMin: number;
  readonly rClip: number;
  readonly samplerKind: SigmaSamplerKind;
  readonly crnSamplerSteps?: number;
  readonly dmdVariant: SigmaDmdVariant;
  readonly timeGrid: SigmaTimeGridKind;
  readonly gammaT: number;
  readonly gammaS: number;
  readonly steeringConeLabel: typeof SIGMA_STEERING_CONE_LABEL;
  readonly cone: SigmaSteeringConeGeometry;
  readonly coplanarDisk: SigmaCoplanarDisk2D;
  readonly rank: SigmaSteeringRank;
  readonly isInvertible2D: boolean;
  readonly conditionNumber: number | null;
  /** Certifies `e_fb <- e_c` is always captured unsteered prior to CFG and Score Temperature. */
  readonly unsteeredSelfCondCarried: true;
  readonly signFlip: SigmaSignFlipStatus;
  readonly basis: SigmaProjectionBasis3D;
  readonly samplerTracks: readonly SigmaSamplerTrackSummary[];
}

/** View 4 (`formation`) Z-axis data-buffer mode (`Trajectory` vs. `Stability`). */
export type SigmaFormationZAxisMode = 'trajectory' | 'stability';

/** Single non-freezing posterior hypothesis braid ribbon (Top-`K` token or `Other` mass ribbon) in View 4. */
export interface SigmaFormationBraidRibbonSummary {
  readonly slotIndex: number;
  readonly rank: number;
  readonly tokenId: number | null;
  readonly tokenText: string;
  readonly isOtherMassRibbon: boolean;
  readonly stepProbs: readonly number[];
}

/** View 4 `A-45` doomed trailing-slot (`i* >= S`) lookahead drag perturbation telemetry. */
export interface SigmaFormationLookaheadDragSummary {
  readonly draggedSlotIndex: number;
  readonly isDoomedTrailingSlot: boolean;
  readonly maxCommittedSlotProbDelta: number;
  readonly maxCommittedSlotEmbedDelta: number;
  readonly perSlotProbDelta: readonly number[];
  readonly committedArgmaxFlipped: boolean;
}

/** View 4 (`formation`) analytical telemetry payload. */
export interface FormationViewTelemetry {
  readonly kind: 'formation';
  readonly zAxisMode: SigmaFormationZAxisMode;
  /** Certifies `Trajectory <-> Stability` performs a true Z-data-buffer swap (never a camera rotation). */
  readonly zAxisSwappedDataBuffer: true;
  /** Certifies piecewise-linear tracks (`U1`/`U2`) or jump stems (`U3`) — never cubic splines. */
  readonly renderingGeometry: 'piecewise_linear' | 'jump_stems';
  readonly samplerKind: SigmaSamplerKind;
  readonly source: SigmaTrajectorySource;
  /** Mandatory quarantine plaque whenever `source === 'AnalyticPosterior'`; `null` on `ExactMiniature`. */
  readonly quarantinePlaque: typeof SIGMA_A77_QUARANTINE_PLAQUE | null;
  readonly blockSize: number;
  readonly numSteps: number;
  readonly commitStrideS: number;
  readonly committedSlotCount: number;
  readonly discardedLookaheadCount: number;
  readonly nominalNfePerToken: number;
  readonly trueNfePerToken: number;
  readonly topKBraids: number;
  /** Max `|sum_{k=1}^K p_(k) + p_other - 1|` across all `(slot, step)` cells. */
  readonly maxBraidMassConservationError: number;
  /** Zero mid-window hard token freezing in continuous Sigma diffusion. */
  readonly midWindowHardFrozenSlots: 0;
  readonly stabilization: readonly SigmaStabilizationEntry[];
  readonly neverStabilizedCount: number;
  readonly braids: readonly SigmaFormationBraidRibbonSummary[];
  readonly lookaheadDrag: SigmaFormationLookaheadDragSummary | null;
  readonly showParadigmCompare: boolean;
  readonly maskedParadigmRef: SigmaIsolatedMaskedParadigmReference | null;
}

/** Discriminated union of view-specific analytical telemetry across all 4 True-3D spatial views. */
export type SigmaViewSpecificTelemetry =
  | MacroViewTelemetry
  | RepresentationViewTelemetry
  | SteeringViewTelemetry
  | FormationViewTelemetry;

// ============================================================================
// 5. UNIFIED 5-PASS WEBGL2 SPATIAL SCENE PAYLOAD
// ============================================================================

/**
 * Frozen 5-pass headless WebGL2 spatial scene payload produced by Views 1-4 and consumed
 * directly by the 5 frozen shared passes (`SolidsPass`, `LinesPass`, `RibbonsPass`,
 * `SheetsPass`, `FlatFlowRibbonsPass`) and optional instanced glass geometry.
 */
export interface SigmaSpatialScene {
  readonly glass?: readonly GlassManifold[];
  readonly floor?: StudioFloor;
  readonly viewId: SigmaSpatial3DViewId;
  readonly coord: SigmaExecutionCoord;
  readonly bounds: AABB;
  readonly cameraPreset: SigmaCameraPreset;
  /** Pass 1 (`SolidsPass`): `SOLID_INSTANCE_FLOATS = 12` floats/instance. */
  readonly solids: Float32Array;
  readonly solidCount: number;
  /** Pass 2 (`LinesPass`): `LINE_INSTANCE_FLOATS = 18` floats/instance. */
  readonly lines: Float32Array;
  readonly lineCount: number;
  /** Pass 3 (`RibbonsPass`): `RIBBON_INSTANCE_FLOATS = 12` floats/instance. */
  readonly ribbons: Float32Array;
  readonly ribbonCount: number;
  /** Pass 5 (`FlatFlowRibbonsPass`): `FLOW_RIBBON_VERTEX_FLOATS = 10` floats/vertex + Uint32 triangle indices. */
  readonly flatFlowVertices: Float32Array;
  readonly flatFlowIndices: Uint32Array;
  /** Pass 4 (`SheetsPass`): `SHEET_INSTANCE_FLOATS = 20`, `SHEET_BASIS_FLOATS = 6`, `SHEET_REVEAL_FLOATS = 4`. */
  readonly sheets: Float32Array;
  readonly sheetBasis: Float32Array;
  readonly sheetReveal: Float32Array;
  readonly sheetCount: number;
  /** Per-sheet audit metadata proving live `RG32F` `TexRect` binding on every `sheetKind in {1, 2}` plate. */
  readonly sheetMaskAuditMeta: readonly SigmaSheetMaskAuditEntry[];
  /** Strictly 2-channel `RG32F` value atlas (`R = value`, `G in {0, 1}` mask flag). */
  readonly atlas: Rg32fValueAtlas;
  readonly atlasAudit: SigmaAtlasLayoutAudit;
  /** Deterministic content-addressed key for GPU `RG32F` upload deduplication. */
  readonly atlasContentKey: string;
  readonly pickBoxes: readonly PickBox[];
  readonly pickMetaByPartId: Readonly<Record<string, SigmaPickBoxMeta>>;
  readonly landmarks: readonly LandmarkAnchor[];
  readonly calipers: readonly DimensionCaliper[];
  readonly provenanceBadges: readonly SigmaProvenanceBadge[];
  readonly summaryMetrics: readonly SigmaSummaryMetric[];
  readonly viewData: SigmaViewSpecificTelemetry;
  /**
   * Optional live camera-position back-to-front depth resort callback for `FlatFlowRibbonsPass`
   * translucent 3D facets (cones, hypersphere shells, braids — no OIT in frozen pass, `Audit §9.2 #3`).
   */
  readonly sortTranslucentForCamera?: (cameraPos: Vec3) => SigmaTranslucentFlowMesh;
  /** Optional focused sheet grids eligible for zoom-adaptive `<= 64`-node on-cell overlays. */
  readonly activeCellGrids?: readonly ActiveSheetCellGrid[];
  /** Optional active hovered/selected cell popover spec. */
  readonly activeCellPopover?: CellPopoverSpec | null;
}

// ============================================================================
// 6. SCENE BUILDER OPTION INTERFACES, DEFAULTS & VALIDATION CONTRACTS
// ============================================================================

/** View 1 (`macro`) 3D scene builder options. */
export interface SigmaMacroSceneOptions {
  /** Focused 1-indexed physical layer (`1..N_L`). */
  readonly focusLayerIndex: number;
  /** 1-indexed physical layer (`1..N_L`) ablated by Live Zero-Out hook (`A-25`), or `null`. */
  readonly ablateLayerIndex: number | null;
  /** `A-76` AR-to-Continuous Opening Beat morph in `[0, 1]`. */
  readonly openingBeatMorph: number;
  readonly cameraViewDir?: Vec3;
  readonly showXRayPrecisionTint?: boolean;
  readonly hoveredPartId?: string | null;
  readonly branchId?: string;
}

/** View 2 (`representation`) 3D scene builder options. */
export interface SigmaRepresentationSceneOptions {
  /** A-60: an actual M5 draw, independent of the candidate slot. */
  readonly modeDDraw?: SigmaModeDDrawDrilldownResult;
  /** Explicit dock position; N is terminal. Standalone previews default to a denoising transition. */
  readonly inspectionStep?: number;
  readonly candidateId?: string;
  readonly stage: SigmaRepresentationStage;
  /** Optional continuous `A-05` morph override in `[0, 1]`. */
  readonly unfoldT?: number;
  readonly basisMode: SigmaBasisMode;
  /** Locked `FP64` `Q_3` basis retained during active pointer drags. */
  readonly lockedBasis?: SigmaProjectionBasis3D;
  readonly slotIndex?: number;
  readonly showA11Proof?: boolean;
  readonly a11ScaleC?: number;
  readonly progressiveK?: number;
  /** Active `A-06` dual-path 3D drag perturbation `delta z_t` (`length === 16`). */
  readonly dragDeltaZ?: Float64Array;
  readonly a68RegKind?: SigmaA68RegKind;
  readonly a68Steps?: number;
  /** Top-`K` anchor optical focus cap (`<= 12`). */
  readonly topKFocus?: number;
  readonly cameraViewDir?: Vec3;
  readonly hoveredPartId?: string | null;
  readonly branchId?: string;
}

/** View 3 (`steering`) 3D scene builder options. */
export interface SigmaSteeringSceneOptions {
  readonly subtab: SigmaSteeringSubtab;
  /** CFG guidance scale `w >= 1`. */
  readonly w: number;
  /** Score temperature `tau in (0, 1]`. */
  readonly tau: number;
  /** Bounded UI slider upper limit `w_max`. */
  readonly wMax?: number;
  /** Bounded UI slider lower limit `tau_min > 0`. */
  readonly tauMin?: number;
  /** Finite 3D cone clipping shell radius `R_clip` (default `2.5`). */
  readonly rClip?: number;
  readonly samplerKind: SigmaSamplerKind;
  /** Number of reverse CRN transitions for `U1`/`U2` comparator tracks (`6 | 16 | 32`, default `6`). */
  readonly crnSamplerSteps?: number;
  readonly dmdVariant?: SigmaDmdVariant;
  readonly slotIndex?: number;
  readonly cameraViewDir?: Vec3;
  readonly hoveredPartId?: string | null;
  readonly branchId?: string;
}

/** View 4 (`formation`) 3D scene builder options. */
export interface SigmaFormationSceneOptions {
  readonly zAxisMode: SigmaFormationZAxisMode;
  /** Commit stride `1 <= S <= L'` driving the Commit-Stride Guillotine. */
  readonly commitStrideS: number;
  /** Trajectory provenance: `'ExactMiniature'` vs. quarantined `'AnalyticPosterior'`. */
  readonly source: SigmaTrajectorySource;
  /** Optional dragged slot index (`0..L'-1`, e.g. doomed slot `i* >= S`), or `null`. */
  readonly draggedSlotIndex?: number | null;
  /** Optional 16D perturbation `delta z_t` applied at `draggedSlotIndex`. */
  readonly dragDeltaZ?: Float64Array;
  readonly showParadigmCompare?: boolean;
  readonly topKBraids?: number;
  readonly cameraViewDir?: Vec3;
  readonly hoveredPartId?: string | null;
  readonly branchId?: string;
}

/** Frozen default options for each of the 4 True-3D spatial scene builders. */
export const DEFAULT_SIGMA_MACRO_SCENE_OPTIONS: SigmaMacroSceneOptions = Object.freeze({
  focusLayerIndex: 13,
  ablateLayerIndex: null,
  openingBeatMorph: 1.0,
  showXRayPrecisionTint: false,
  hoveredPartId: null,
});

export const DEFAULT_SIGMA_REPRESENTATION_SCENE_OPTIONS: SigmaRepresentationSceneOptions =
  Object.freeze({
    stage: 'readout',
    unfoldT: 0.0,
    basisMode: 'trajectory',
    slotIndex: 0,
    showA11Proof: false,
    a11ScaleC: 1.0,
    progressiveK: 6,
    a68RegKind: 'ms_susreg',
    a68Steps: 12,
    topKFocus: 12,
    hoveredPartId: null,
  });

export const DEFAULT_SIGMA_STEERING_SCENE_OPTIONS: SigmaSteeringSceneOptions = Object.freeze({
  subtab: 'cfg',
  w: 2.0,
  tau: 0.75,
  wMax: 4.0,
  tauMin: 0.25,
  rClip: 2.5,
  samplerKind: 'U2_ddim',
  crnSamplerSteps: 6,
  dmdVariant: 'paper_alg3_M',
  slotIndex: 0,
  hoveredPartId: null,
});

export const DEFAULT_SIGMA_FORMATION_SCENE_OPTIONS: SigmaFormationSceneOptions = Object.freeze({
  zAxisMode: 'trajectory',
  commitStrideS: 4,
  source: 'ExactMiniature',
  draggedSlotIndex: null,
  showParadigmCompare: false,
  topKBraids: 4,
  hoveredPartId: null,
});

/** Mapped 3D view ID -> view-specific option contract dictionary. */
export interface SigmaSceneOptionsByView {
  readonly macro: SigmaMacroSceneOptions;
  readonly representation: SigmaRepresentationSceneOptions;
  readonly steering: SigmaSteeringSceneOptions;
  readonly formation: SigmaFormationSceneOptions;
}

/** Canonical headless 3D scene builder function signature. */
export type SigmaSceneBuilder<TOptions> = (
  session: SigmaSession,
  options?: Partial<TOptions>,
) => SigmaSpatialScene;

export type SigmaMacroSceneBuilder = SigmaSceneBuilder<SigmaMacroSceneOptions>;
export type SigmaRepresentationSceneBuilder = SigmaSceneBuilder<SigmaRepresentationSceneOptions>;
export type SigmaSteeringSceneBuilder = SigmaSceneBuilder<SigmaSteeringSceneOptions>;
export type SigmaFormationSceneBuilder = SigmaSceneBuilder<SigmaFormationSceneOptions>;

/** Exhaustive 4-view True-3D scene builder registry exported by `src/sigma/scene/index.ts`. */
export interface SigmaSceneBuilderRegistry {
  readonly macro: SigmaMacroSceneBuilder;
  readonly representation: SigmaRepresentationSceneBuilder;
  readonly steering: SigmaSteeringSceneBuilder;
  readonly formation: SigmaFormationSceneBuilder;
}

/** Summary statistics produced by `validateSigmaSpatialScene()`. */
export interface SigmaSceneValidationStats {
  readonly viewId: SigmaSpatial3DViewId;
  readonly solidCount: number;
  readonly lineCount: number;
  readonly ribbonCount: number;
  readonly sheetCount: number;
  readonly flatFlowVertexCount: number;
  readonly flatFlowTriangleCount: number;
  readonly pickBoxCount: number;
  readonly landmarkCount: number;
  readonly caliperCount: number;
  readonly atlasByteLength: number;
  readonly atlasUtilization: number;
  readonly nonFiniteFloatCount: number;
  readonly forbiddenStringCount: number;
  readonly causalMaskViolationCount: number;
}

/** Validation options for `validateSigmaSpatialScene()` in `src/sigma/scene/provenance.ts`. */
export interface SigmaSceneValidationOptions {
  /** When `true` (default), throws `SigmaCausalMaskError` on missing `RG32F` mask binding (`Audit §9.2 #1`). */
  readonly throwOnCausalMaskViolation?: boolean;
  /** Optional explicit per-view byte ceiling override (defaults to `getSigmaViewDescriptor(viewId).atlasBudgetBytes`). */
  readonly maxAtlasBytes?: number;
}

/** Structured validation output from headless scene integrity checks (`provenance.ts` & tests). */
export interface SigmaSceneValidationResult {
  readonly ok: boolean;
  readonly errors: readonly string[];
  readonly warnings: readonly string[];
  readonly stats: SigmaSceneValidationStats;
}
