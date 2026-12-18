/**
 * Isolated 4-Act / 16-Beat Guided Tour Contracts for Small TwoTower 209M
 * (`src/tt209m/story/types.ts`).
 *
 * Strictly zero DOM, zero WebGL, zero Node built-ins.
 */

import type { CameraPose } from '../../render/camera';
import type { Tt209mSessionState, MiniWorkspace } from '../session';
import type {
  Tt209mArmId,
  Tt209mEpistemicBadge,
  Tt209mViewId,
} from '../types';

export type Tt209mTourActId = 'act1' | 'act2' | 'act3' | 'act4';

export interface Tt209mTourAct {
  readonly id: Tt209mTourActId;
  readonly number: 1 | 2 | 3 | 4;
  readonly title: string;
}

export interface Tt209mTourBeat {
  readonly index: number;
  readonly id: string;
  readonly actId: Tt209mTourActId;
  readonly title: string;
  readonly narration: string;
  readonly badge: Tt209mEpistemicBadge;
  readonly viewId: Tt209mViewId;
  readonly activeArmId: Tt209mArmId;
  readonly compareArmId?: Tt209mArmId;
  readonly statePatch: Partial<Tt209mSessionState>;
  readonly cameraPose?: Partial<CameraPose>;
  readonly openDrawerTab?: 'inspect' | 'ledger' | 'sim' | null;
}

export interface Tt209mFreeExploreRestoreSnapshot {
  readonly workspace?: MiniWorkspace;
  readonly statsOpen?: boolean;
  readonly drawerState?: {
    ledgerFilter: string;
    miniArm: import('../types').Tt209mCoreArmId | null;
    miniSteps?: import('../miniEngine').Tt209mMiniStepPreset;
    miniStepIdx?: number;
  };
  readonly sessionState: Tt209mSessionState;
  readonly drawerOpen: boolean;
  readonly drawerTab: 'inspect' | 'ledger' | 'sim';
  readonly cameraPose: CameraPose | null;
}

export interface Tt209mTourRuntimeState {
  readonly active: boolean;
  readonly retainedLogitBytes: number;
  readonly currentIndex: number;
  readonly totalBeats: number;
  readonly currentBeat: Tt209mTourBeat;
}

export interface Tt209mGuidedTourController {
  start(restoreSnapshot: Tt209mFreeExploreRestoreSnapshot): Tt209mTourRuntimeState;
  exit(): Tt209mFreeExploreRestoreSnapshot | null;
  next(): Tt209mTourRuntimeState;
  prev(): Tt209mTourRuntimeState;
  goTo(index: number): Tt209mTourRuntimeState;
  getState(): Tt209mTourRuntimeState;
  getBeats(): readonly Tt209mTourBeat[];
}
