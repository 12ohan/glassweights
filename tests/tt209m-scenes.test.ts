import { describe, expect, it } from 'vitest';
import { loadTt209mTraces } from '../src/tt209m/dataLoader';
import {
  buildTt209mSpatialScene,
  TT209M_EXPECTED_4VIEW_ATLAS_BYTES,
  TT209M_RG32F_MAX_BYTES,
  TT209M_SPATIAL_3D_VIEW_IDS,
  validateTt209mSceneGeometry,
} from '../src/tt209m/scene';
import { createTt209mSession } from '../src/tt209m/session';
import { ALL_ARM_IDS } from '../src/tt209m/types';

describe('TT209M 4-View 3D WebGL2 Scenes & RG32F Atlas Budget', () => {
  it('enforces exact 384 KiB combined 4-view RG32F atlas budget <= 512 KiB and binary G channel', async () => {
    const traces = await loadTt209mTraces();
    const session = createTt209mSession();
    const spec = session.getSpec();

    let combinedBytes = 0;
    for (const viewId of TT209M_SPATIAL_3D_VIEW_IDS) {
      const scene = buildTt209mSpatialScene(
        viewId,
        spec,
        session.getState(),
        traces,
        session.getActiveBranch().mbeRollback,
      );
      const val = validateTt209mSceneGeometry(scene);
      expect(val.ok, `Scene ${viewId} validation errors: ${val.errors.join(', ')}`).toBe(true);
      expect(scene.solidCount).toBeGreaterThan(0);
      expect(scene.sheetCount).toBeGreaterThan(0);
      expect(scene.landmarks.length).toBeGreaterThan(0);
      expect(scene.atlas.data.byteLength).toBeLessThanOrEqual(TT209M_RG32F_MAX_BYTES);
      combinedBytes += scene.atlas.data.byteLength;
    }
    expect(combinedBytes).toBe(TT209M_EXPECTED_4VIEW_ATLAS_BYTES);
    expect(combinedBytes).toBeLessThanOrEqual(TT209M_RG32F_MAX_BYTES);
  });

  it('builds valid scenes across all 6 arms, submodes, policies, and both traces=null and traces=loaded', async () => {
    const traces = await loadTt209mTraces();
    const session = createTt209mSession();
    const spec = session.getSpec();

    for (const armId of ALL_ARM_IDS) {
      session.patchState({
        activeArmId: armId,
        divergenceRef: armId === 'case_b' ? 'vsTowerBInit' : 'vsTowerA',
        niahCondition: 'reordered_0to2',
        showE1bCompanion: true,
        bridgeSubmode: armId === 'case_b' ? 'bridge' : 'dct_d4',
        mbePolicy: armId === 'case_b' ? 'zero_right_slot' : 'tiled',
      });
      for (const viewId of TT209M_SPATIAL_3D_VIEW_IDS) {
        for (const tr of [null, traces] as const) {
          const scene = buildTt209mSpatialScene(
            viewId,
            spec,
            session.getState(),
            tr,
            session.getActiveBranch().mbeRollback,
          );
          const val = validateTt209mSceneGeometry(scene);
          expect(val.ok, `${armId}/${viewId} errors: ${val.errors.join(', ')}`).toBe(true);
        }
      }
    }
  });
});
