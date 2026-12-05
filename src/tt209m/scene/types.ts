/**
 * Shared Headless 3D Spatial Scene, Atlas, Picking & View Contracts
 * for Small TwoTower 209M (`src/tt209m/scene/types.ts`).
 *
 * Strictly zero DOM, zero WebGL, zero Node built-ins, zero `Math.random()`.
 */

import type { AABB, CameraPose } from '../../render/camera';
import type { PickBox } from '../../render/pick';
import type { DimensionCaliper, LandmarkAnchor, Vec3 } from '../../render/primitives';
import type { Rg32fValueAtlas, TexRect } from '../../scene/atlasPacker';
import type {
  Tt209mEpistemicBadge,
  Tt209mNative2DViewId,
  Tt209mSpatial3DViewId,
  Tt209mViewId,
} from '../types';

export type { Tt209mNative2DViewId, Tt209mSpatial3DViewId, Tt209mViewId };

export const TT209M_SPATIAL_3D_VIEW_IDS: readonly Tt209mSpatial3DViewId[] = Object.freeze([
  'macro',
  'splicing',
  'bridge_dct',
  'mbe_rollback',
]);

export const TT209M_NATIVE_2D_VIEW_IDS: readonly Tt209mNative2DViewId[] = Object.freeze([
  'repair',
  'samplers',
  'scoreboard',
]);

export const TT209M_RG32F_MAX_BYTES = 524_288 as const;
export const TT209M_EXPECTED_4VIEW_ATLAS_BYTES = 393_216 as const;

export interface Tt209mViewDescriptor {
  readonly id: Tt209mViewId;
  readonly viewNumber: 1 | 2 | 3 | 4 | 5 | 6 | 7;
  readonly kind: '3d' | '2d';
  readonly label: string;
  readonly shortLabel: string;
  readonly description: string;
  readonly atlasWidth: number;
  readonly atlasHeight: number;
  readonly atlasBudgetBytes: number;
  readonly defaultCameraPose: CameraPose;
}

export const TT209M_VIEW_DESCRIPTORS: readonly Tt209mViewDescriptor[] = Object.freeze([
  {
    id: 'macro',
    viewNumber: 1,
    kind: '3d',
    label: '1. 2×24L Macro & Divergence',
    shortLabel: 'Macro 2×24L',
    description: 'Frozen Royer Tower A vs Trained Tower B (4+2 arms), interface bridge/D4, and cross-tower drift.',
    atlasWidth: 128,
    atlasHeight: 128,
    atlasBudgetBytes: 128 * 128 * 8,
    defaultCameraPose: {
      target: [0, 4.9, 0.2],
      azimuthDeg: 28,
      elevationDeg: 17,
      distance: 25.0,
      fovDeg: 35,
    },
  },
  {
    id: 'splicing',
    viewNumber: 2,
    kind: '3d',
    label: '2. NIAH Splicing & Sinks',
    shortLabel: 'Splicing & NIAH',
    description: 'Real-checkpoint 4×240 splicing & reordering trace showing 26× chunk-start sink suppression.',
    atlasWidth: 128,
    atlasHeight: 128,
    atlasBudgetBytes: 128 * 128 * 8,
    defaultCameraPose: {
      target: [0, 1.5, 0.2],
      azimuthDeg: 20,
      elevationDeg: 27,
      distance: 21.0,
      fovDeg: 34,
    },
  },
  {
    id: 'bridge_dct',
    viewNumber: 3,
    kind: '3d',
    label: '3. Bridge SVD & DCT/D4',
    shortLabel: 'Bridge & DCT/D4',
    description: 'Case B rank-256 bridge SVD + W_dil + 2.9× ln_2 drift, or DCT-II cond=1.0 slots & D4 β/τ.',
    atlasWidth: 128,
    atlasHeight: 64,
    atlasBudgetBytes: 128 * 64 * 8,
    defaultCameraPose: {
      target: [0, 2.2, 0],
      azimuthDeg: 26,
      elevationDeg: 24,
      distance: 18.5,
      fovDeg: 34,
    },
  },
  {
    id: 'mbe_rollback',
    viewNumber: 4,
    kind: '3d',
    label: '4. MBE 2B & Rollback',
    shortLabel: 'MBE & Rollback',
    description: 'K=2 MBE 2B=32 boundary repair, NoPE slot collision vs 33-slot/zero-right rescue, and >2.09M× rollback.',
    atlasWidth: 128,
    atlasHeight: 64,
    atlasBudgetBytes: 128 * 64 * 8,
    defaultCameraPose: {
      target: [0, 1.8, 0],
      azimuthDeg: 22,
      elevationDeg: 25,
      distance: 18.5,
      fovDeg: 34,
    },
  },
  {
    id: 'repair',
    viewNumber: 5,
    kind: '2d',
    label: '5. Bidir Repair (E3a/E3b)',
    shortLabel: 'Bidir Repair',
    description: 'E3a suffix reversal AR vs Bidir + T=16 unmasking trajectory and E3b mini-CRB localization/repair.',
    atlasWidth: 0,
    atlasHeight: 0,
    atlasBudgetBytes: 0,
    defaultCameraPose: {
      target: [0, 0, 0],
      azimuthDeg: 0,
      elevationDeg: 20,
      distance: 14,
      fovDeg: 34,
    },
  },
  {
    id: 'samplers',
    viewNumber: 6,
    kind: '2d',
    label: '6. S2D2 & EDLM Samplers',
    shortLabel: 'Samplers (256-tok)',
    description: '256-token Static T=16, S2D2 reject_only (min-H < 4.0 canary), and EDLM k=8 ESS replay.',
    atlasWidth: 0,
    atlasHeight: 0,
    atlasBudgetBytes: 0,
    defaultCameraPose: {
      target: [0, 0, 0],
      azimuthDeg: 0,
      elevationDeg: 20,
      distance: 14,
      fovDeg: 34,
    },
  },
  {
    id: 'scoreboard',
    viewNumber: 7,
    kind: '2d',
    label: '7. Scoreboard & Audits',
    shortLabel: 'Scoreboard & T1',
    description: 'Stage D 4+2 arm scoreboard, 64-pt training curves, EXPLORATORY WSD 1B–3B, and 0 B-diff T1 audits.',
    atlasWidth: 0,
    atlasHeight: 0,
    atlasBudgetBytes: 0,
    defaultCameraPose: {
      target: [0, 0, 0],
      azimuthDeg: 0,
      elevationDeg: 20,
      distance: 14,
      fovDeg: 34,
    },
  },
]);

export function isTt209mSpatial3DView(viewId: Tt209mViewId): viewId is Tt209mSpatial3DViewId {
  return (TT209M_SPATIAL_3D_VIEW_IDS as readonly string[]).includes(viewId);
}

export function isTt209mNative2DView(viewId: Tt209mViewId): viewId is Tt209mNative2DViewId {
  return (TT209M_NATIVE_2D_VIEW_IDS as readonly string[]).includes(viewId);
}

export function getTt209mViewDescriptor(viewId: Tt209mViewId): Tt209mViewDescriptor {
  return TT209M_VIEW_DESCRIPTORS.find((d) => d.id === viewId) ?? TT209M_VIEW_DESCRIPTORS[0]!;
}

export interface Tt209mSceneAtlasRect {
  readonly id: string;
  readonly x0: number;
  readonly y0: number;
  readonly cols: number;
  readonly rows: number;
  readonly texRect: TexRect;
}

export interface Tt209mSceneMetricLine {
  readonly label: string;
  readonly value: string;
  readonly tone?: 'neutral' | 'good' | 'warn' | 'accent';
}

export interface Tt209mSpatialScene {
  readonly viewId: Tt209mSpatial3DViewId;
  readonly title: string;
  readonly subtitle: string;
  readonly epistemicBadge: Tt209mEpistemicBadge;
  readonly solids: Float32Array;
  readonly solidCount: number;
  readonly lines: Float32Array;
  readonly lineCount: number;
  readonly ribbons: Float32Array;
  readonly ribbonCount: number;
  readonly flatFlowVertices: Float32Array;
  readonly flatFlowIndices: Uint32Array;
  readonly sheets: Float32Array;
  readonly sheetBasis: Float32Array;
  readonly sheetReveal: Float32Array;
  readonly sheetCount: number;
  readonly atlas: Rg32fValueAtlas;
  readonly atlasKey: string;
  readonly atlasRects: readonly Tt209mSceneAtlasRect[];
  readonly bounds: AABB;
  readonly defaultCameraPose: CameraPose;
  readonly pickBoxes: readonly PickBox[];
  readonly landmarks: readonly LandmarkAnchor[];
  readonly calipers: readonly DimensionCaliper[];
  readonly summaryMetrics: readonly Tt209mSceneMetricLine[];
}

export interface Tt209mSceneValidationResult {
  readonly ok: boolean;
  readonly errors: readonly string[];
}

export type { Vec3 };
