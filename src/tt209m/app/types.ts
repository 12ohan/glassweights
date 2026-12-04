/**
 * Browser App Shell Contracts, Debug Snapshot Types & Standalone Switcher
 * Metadata for Small TwoTower 209M (`src/tt209m/app/types.ts`).
 */

import type { ModelEntryMeta } from '../../shared/modelRegistry';
import type { Tt209mArmId, Tt209mViewId } from '../types';

export const TT209M_APP_THEME = 'light' as const;

export const TT209M_STANDALONE_MODEL_META: ModelEntryMeta = Object.freeze({
  id: 'tt209m',
  shortLabel: 'TwoTower-209M',
  title: 'Small TwoTower 209M (4+2 Arms)',
  subtitle: '2×24L Pure Transformer · Dilution D4 + Case B',
  pathSuffix: 'tt209m/',
  testId: 'nav-to-tt209m',
});

export type Tt209mDrawerTabId = 'inspect' | 'ledger' | 'sim';

export interface Tt209mSpatialDebugSnapshot {
  readonly viewId: Tt209mViewId;
  readonly viewKind: '3d' | '2d';
  readonly activeArmId: Tt209mArmId;
  readonly compareArmId: Tt209mArmId;
  readonly selectedLayer: number;
  readonly showBonusArms: boolean;
  readonly tracesLoaded: boolean;
  readonly glErrorCount: number;
  readonly rafActive: boolean;
  readonly frameCount: number;
  readonly atlasKey: string | null;
  readonly atlasByteLength: number;
  readonly atlasUploadCount: number;
  readonly drawerOpen: boolean;
  readonly drawerTab: Tt209mDrawerTabId;
  readonly tourActive: boolean;
  readonly tourBeatIndex: number;
  readonly memoryTotalBytes: number;
  readonly memoryWithin12MiB: boolean;
}

export interface Tt209mSpatialDebugHandle {
  readonly rafActive: boolean;
  getSnapshot(): Tt209mSpatialDebugSnapshot;
}

export interface Tt209mAppMountOptions {
  readonly baseUrl?: string;
  readonly initialView?: Tt209mViewId;
  readonly initialArm?: Tt209mArmId;
}

export interface Tt209mSpatialAppHandle {
  destroy(): void;
  dispose(): void;
  getSnapshot(): Tt209mSpatialDebugSnapshot;
  setView(viewId: Tt209mViewId): void;
  setArm(armId: Tt209mArmId): void;
}

declare global {
  interface Window {
    __tt209mSpatialDebug?: Tt209mSpatialDebugHandle;
  }
}
