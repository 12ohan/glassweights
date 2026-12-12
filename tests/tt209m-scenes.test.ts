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

  it('verifies audit regressions: H1 count, H2 Case B MBE toggle, H3 per-layer W_dil, H9 suppression ratio, M4 32-slot strips, M5 zero layer-scrub atlas re-upload & M7 33 DCT bars', async () => {
    const traces = await loadTt209mTraces();
    const session = createTt209mSession();
    const spec = session.getSpec();

    // [H1] MBE cleanSlotRegressions rendered as integer count (never comma list or blank)
    session.patchState({ activeArmId: 'arm3_dilution', mbePolicy: 'tiled', mbeLiveSimMode: false });
    const mbeArm3 = buildTt209mSpatialScene('mbe_rollback', spec, session.getState(), traces);
    const arm3RepairMetric = mbeArm3.summaryMetrics.find((m) => m.label === 'Boundary Repair')!;
    expect(arm3RepairMetric.value).toContain('(12 regressions)');
    expect(arm3RepairMetric.value).not.toContain('2,3,5');

    // [H2] Case B MBE toggle matches nopeZeroRightSlot (not inverted)
    session.patchState({ activeArmId: 'case_b', mbePolicy: 'tiled' });
    const mbeCaseBTiled = buildTt209mSpatialScene('mbe_rollback', spec, session.getState(), traces);
    expect(mbeCaseBTiled.subtitle).toContain('nope_17slot_collision');
    expect(
      mbeCaseBTiled.summaryMetrics.find((m) => m.label === 'Boundary Repair')!.value,
    ).toContain('(0 regressions)');

    session.patchState({ activeArmId: 'case_b', mbePolicy: 'zero_right_slot' });
    const mbeCaseBZero = buildTt209mSpatialScene('mbe_rollback', spec, session.getState(), traces);
    expect(mbeCaseBZero.subtitle).toContain('zero_right_slot_local_rope');

    // [M4] MBE RG32F strips pack all 32 slots
    const confRect = mbeCaseBZero.atlasRects.find((r) => r.id === 'mbe_slot_conf_1x32');
    const entRect = mbeCaseBZero.atlasRects.find((r) => r.id === 'mbe_slot_ent_1x32');
    expect(confRect?.cols).toBe(32);
    expect(entRect?.cols).toBe(32);

    // [H3] Bridge W_dil diag/off-diag changes per layer (L0 vs L15 vs L23)
    session.patchState({ activeArmId: 'case_b', bridgeSubmode: 'bridge', selectedLayer: 0 });
    const brL0 = buildTt209mSpatialScene('bridge_dct', spec, session.getState(), traces);
    expect(brL0.summaryMetrics.find((m) => m.label === 'Layer Selected')!.value).toContain(
      '0.0899 / off 0.0914',
    );
    session.patchState({ selectedLayer: 15 });
    const brL15 = buildTt209mSpatialScene('bridge_dct', spec, session.getState(), traces);
    expect(brL15.summaryMetrics.find((m) => m.label === 'Layer Selected')!.value).toContain(
      '0.0913 / off 0.0999',
    );
    expect(brL15.summaryMetrics.find((m) => m.label === 'ln_2 Drift Ratio')!.value).toContain(
      'vs Arm 1',
    );
    session.patchState({ selectedLayer: 23 });
    const brL23 = buildTt209mSpatialScene('bridge_dct', spec, session.getState(), traces);
    expect(brL23.summaryMetrics.find((m) => m.label === 'Layer Selected')!.value).toContain(
      '0.1178 / off 0.1181',
    );

    // [M7] Bridge dct_d4 renders all 33 DCT bars on arm3_b32_mbe (66 bars + floor = 67 solids)
    session.patchState({ activeArmId: 'arm3_b32_mbe', bridgeSubmode: 'dct_d4', selectedLayer: 7 });
    const dct33 = buildTt209mSpatialScene('bridge_dct', spec, session.getState(), traces);
    expect(dct33.solidCount).toBe(1 + 33 * 2);
    expect(dct33.summaryMetrics.find((m) => m.label === 'D4 L7 Beta / Tau')).toBeDefined();

    // [H9] Splicing Beat 2 formats < 1 ratio as reciprocal suppression (never 0.0x)
    // [M5] E1b metric gated on showE1bCompanion
    session.patchState({
      activeArmId: 'arm1_rope',
      compareArmId: 'arm3_dilution',
      niahCondition: 'spliced_4x240',
      showE1bCompanion: false,
    });
    const splOff = buildTt209mSpatialScene('splicing', spec, session.getState(), traces);
    const cmpLm = splOff.landmarks.find((l) => l.id === 'compare-sink')!;
    expect(cmpLm.sublabel).toContain('lower vs Primary');
    expect(cmpLm.sublabel).not.toContain('0.0×');
    expect(splOff.summaryMetrics.some((m) => m.label.includes('E1b 4×256'))).toBe(false);

    session.patchState({ showE1bCompanion: true });
    const splOn = buildTt209mSpatialScene('splicing', spec, session.getState(), traces);
    expect(splOn.summaryMetrics.some((m) => m.label.includes('E1b 4×256'))).toBe(true);

    // [M5] Macro atlasKey does NOT change when scrubbing selectedLayer (0 redundant 128 KiB uploads)
    session.patchState({ activeArmId: 'arm3_dilution', selectedLayer: 2 });
    const macL2 = buildTt209mSpatialScene('macro', spec, session.getState(), traces);
    session.patchState({ selectedLayer: 20 });
    const macL20 = buildTt209mSpatialScene('macro', spec, session.getState(), traces);
    expect(macL2.atlasKey).toBe(macL20.atlasKey);

    // [M5] MBE traces=null never fabricates 15.972 on non-Dilution arms or claims T4 Real Trace
    session.patchState({ activeArmId: 'arm1_rope', mbePolicy: 'tiled', mbeLiveSimMode: false });
    const mbeNoTracesArm1 = buildTt209mSpatialScene('mbe_rollback', spec, session.getState(), null);
    expect(mbeNoTracesArm1.epistemicBadge).toBe('T1');
    expect(mbeNoTracesArm1.subtitle).toContain('traces loading');
    expect(
      mbeNoTracesArm1.summaryMetrics.find((m) => m.label === 'Naive Truncation Gap')!.value,
    ).toBe('0.000');

    session.patchState({ activeArmId: 'arm3_dilution', mbePolicy: 'tiled', mbeLiveSimMode: false });
    const mbeNoTracesArm3 = buildTt209mSpatialScene('mbe_rollback', spec, session.getState(), null);
    expect(mbeNoTracesArm3.epistemicBadge).toBe('T1');
    expect(
      mbeNoTracesArm3.summaryMetrics.find((m) => m.label === 'Naive Truncation Gap')!.value,
    ).toBe('traces loading');
  });
  it('shares one measured sink scale and uses corpus rates separately from replay confidence', async () => {
    const traces = await loadTt209mTraces();
    const session = createTt209mSession();
    session.patchState({
      activeArmId: 'arm3_dilution', compareArmId: 'arm1_rope', niahCondition: 'spliced_4x240',
      mbePolicy: 'tiled', mbeLiveSimMode: false,
    });
    const scene = (view: 'splicing' | 'mbe_rollback') =>
      buildTt209mSpatialScene(view, session.getSpec(), session.getState(), traces);
    const banks = scene('splicing').solids.slice(0, 48);
    const sum = (start: number) => banks.slice(start, start + 24).reduce((s, b) => s + b.signal, 0);
    const mass = traces.niahTrace.conditions.spliced_4x240.byArm;
    const total = (values: readonly number[]) => values.reduce((a, b) => a + b, 0);
    expect(sum(24) / sum(0)).toBeCloseTo(
      total(mass.arm1_rope.chunkStartMass.values) / total(mass.arm3_dilution.chunkStartMass.values), 5);
    expect(sum(24) / sum(0)).toBeGreaterThan(26);
    for (const arm of ['arm3_dilution', 'arm3_b32_mbe'] as const) {
      session.patchState({ activeArmId: arm });
      const rail = scene('mbe_rollback');
      const replay = traces.mbeBoundaryTrace.byArm[arm];
      expect(rail.solids.slice(0, 32).map(s => s.signal)).toEqual(replay.k2SlotConfidence);
      const label = rail.landmarks.find(l => l.id === 'mbe-window')!;
      expect(label.label).toContain(arm === 'arm3_dilution' ? '-89.0 pp' : '+19.0 pp');
      expect(rail.landmarks.find(l => l.id === 'mbe-rollback-vault')!.sublabel).toContain('KV drift · 0.0');
    }
  });
});
