/**
 * Unified 4-View Headless 3D Spatial Scene Dispatcher (`src/tt209m/scene/index.ts`).
 *
 * Strictly zero DOM, zero WebGL, zero Node built-ins.
 */

import type { MiniMbeRollbackCheckResult } from '../miniEngine';
import type { Tt209mSessionState } from '../session';
import type { Tt209mSpecBundle, Tt209mTracesBundle } from '../types';
import { buildTt209mBridgeDctScene } from './bridgeDctScene';
import { buildTt209mMacroScene } from './macroScene';
import { buildTt209mMbeRollbackScene } from './mbeRollbackScene';
import { validateTt209mSceneGeometry } from './provenance';
import { buildTt209mSplicingScene } from './splicingScene';
import type { Tt209mSpatial3DViewId, Tt209mSpatialScene } from './types';

export * from './types';
export * from './provenance';
export * from './macroScene';
export * from './splicingScene';
export * from './bridgeDctScene';
export * from './mbeRollbackScene';

export function buildTt209mSpatialScene(
  viewId: Tt209mSpatial3DViewId,
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
  liveMiniRollback?: MiniMbeRollbackCheckResult | null,
  tracesError?: string | null,
): Tt209mSpatialScene {
  let scene: Tt209mSpatialScene;
  switch (viewId) {
    case 'macro':
      scene = buildTt209mMacroScene(spec, state, traces, tracesError);
      break;
    case 'splicing':
      scene = buildTt209mSplicingScene(spec, state, traces, tracesError);
      break;
    case 'bridge_dct':
      scene = buildTt209mBridgeDctScene(spec, state);
      break;
    case 'mbe_rollback':
      scene = buildTt209mMbeRollbackScene(spec, state, traces, liveMiniRollback, tracesError);
      break;
  }

  const validation = validateTt209mSceneGeometry(scene);
  if (!validation.ok) {
    throw new Error(
      `Invalid tt209m spatial scene "${viewId}": ${validation.errors.join('; ')}`,
    );
  }
  return scene;
}
