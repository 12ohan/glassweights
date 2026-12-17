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
    ).toBe('traces loading');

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

it('separates read-only Gate 0 from numerical rollback and rollback bytes', async () => {
  const s = createTt209mSession();
  const t = await loadTt209mTraces();
  const metric = (traces: typeof t | null, label: string) => buildTt209mSpatialScene(
    'mbe_rollback', s.getSpec(), { ...s.getState(), activeArmId: 'arm3_dilution' }, traces
  ).summaryMetrics.find(m => m.label === label)?.value;
  expect(metric(t, 'Read-only SHA-1')).toBe('Invariant PASS');
  expect(metric(t, 'Rollback SHA-1')).toBe('Changed');
  expect(metric(t, 'Rollback tolerance')).toBe('PASS');
  expect(metric(null, 'Read-only SHA-1')).toBe('Unknown');
});

it('failed replay has no ghost banks, error columns, T4 claims or fake measured zeros', () => {
  const s = createTt209mSession();
  for (const id of ['macro', 'splicing', 'mbe_rollback'] as const) {
    const scene = buildTt209mSpatialScene(id, s.getSpec(), s.getState(), null, null, 'HTTP 503');
    expect(scene.subtitle).toContain('unavailable');
    expect(scene.epistemicBadge).not.toBe('T4');
    if (id !== 'macro') expect(scene.floor.contacts).toHaveLength(0);
  }
});

it('keys actual RG32F inputs, not rollback controls; uses absolute cosine and a distinct comparator', async () => {
  const traces = await loadTt209mTraces();
  const s = createTt209mSession({ activeArmId: 'arm1_rope', divergenceRef: 'vsTowerBInit' });
  expect(s.getState().divergenceRef).toBe('vsTowerA');
  expect(s.getState().compareArmId).not.toBe('arm1_rope');
  const scene = (view: 'mbe_rollback' | 'macro', t = traces) =>
    buildTt209mSpatialScene(view, s.getSpec(), s.getState(), t, s.getActiveBranch().mbeRollback);
  expect(scene('mbe_rollback').summaryMetrics.some(m => m.value.includes('not applicable'))).toBe(true);
  s.patchState({ activeArmId: 'arm3_b32_mbe' });
  const base = scene('mbe_rollback');
  expect(base.sheets.at(-1)?.valueScale).toBe(1);
  s.patchState({ mbeRollbackMode: 'naive', mbeLiveSimMode: true });
  const rerender = scene('mbe_rollback');
  expect(base.atlasKey).toBe(rerender.atlasKey);
  expect(Buffer.from(base.atlas.data.buffer)).toEqual(Buffer.from(rerender.atlas.data.buffer));
  const edited = structuredClone(traces);
  (edited.mbeBoundaryTrace.byArm.arm3_b32_mbe.k2SlotConfidence as number[])[0] += 0.01;
  expect(scene('mbe_rollback', edited).atlasKey).not.toBe(base.atlasKey);
  s.patchState({ activeArmId: 'case_b', compareArmId: 'arm2_nope' });
  const macro = scene('macro'), tiled = scene('mbe_rollback');
  s.patchState({ divergenceRef: 'vsTowerBInit', mbePolicy: 'zero_right_slot' });
  expect(scene('macro').atlasKey).not.toBe(macro.atlasKey);
  expect(scene('mbe_rollback').atlasKey).not.toBe(tiled.atlasKey);
  expect(s.getState().compareArmId).toBe('arm2_nope');
  s.patchState({ activeArmId: 'arm1_rope', compareArmId: 'arm2_nope_option2c', showBonusArms: false });
  expect(s.getState().compareArmId).not.toBe('arm1_rope');
});

it('never substitutes an opposite policy for a missing boundary replay', async () => {
  const t = structuredClone(await loadTt209mTraces());
  const s = createTt209mSession({ activeArmId: 'case_b', mbePolicy: 'tiled' });
  Reflect.deleteProperty(t.mbeBoundaryTrace.alternateSlotPolicyByArm, 'case_b');
  const scene = buildTt209mSpatialScene('mbe_rollback', s.getSpec(), s.getState(), t);
  expect(scene.subtitle).toContain('Missing replay');
  expect(scene.summaryMetrics.find(m => m.label === 'Boundary Repair')).toMatchObject({
    tone: 'neutral', value: 'Missing replay',
  });
  expect(scene.floor.contacts).toHaveLength(0);
});

it('does not normalize a missing primary bank to zero', async () => {
  const t = structuredClone(await loadTt209mTraces());
  const s = createTt209mSession();
  Reflect.deleteProperty(t.niahTrace.conditions.spliced_4x240.byArm, 'arm3_dilution');
  const scene = buildTt209mSpatialScene('splicing', s.getSpec(), s.getState(), t);
  expect(scene.floor.contacts).toHaveLength(1);
  expect(scene.landmarks.find(m => m.id === 'compare-sink')?.sublabel).toBe('Missing replay');
  expect(scene.summaryMetrics.find(m => m.label === 'Chunk starts')?.tone).toBe('neutral');
});


it('keeps frozen Tower A provenance unchanged across arms sharing A and labels denoiser sink on Tower B (#40)', async () => {
  const traces = await loadTt209mTraces();
  const s = createTt209mSession();
  const buildMacro = (armId: (typeof ALL_ARM_IDS)[number]) =>
    buildTt209mSpatialScene('macro', s.getSpec(), { ...s.getState(), activeArmId: armId }, traces);

  // Arm 3, Case B, and B=32 MBE all share frozen dilution_nope Tower A (sink summary mean 0.0419 = 4.19%)
  const dilutionArms = ['arm3_dilution', 'case_b', 'arm3_b32_mbe'] as const;
  const dilutionScenes = dilutionArms.map(buildMacro);
  const towerAProfile = (sc: ReturnType<typeof buildMacro>) => {
    const boxes = sc.pickBoxes.filter(p => p.towerRole === 'context');
    const solids = sc.solids.filter(sl => sl.center[0] < 0);
    const landmark = sc.landmarks.find(l => l.id === 'tower-a-spine');
    const summary = sc.summaryMetrics.find(m => m.label.includes('Tower A') && m.label.includes('Sink'));
    return {
      tags: boxes.map(b => b.semanticTag),
      extents: solids.map(sl => sl.extent),
      signals: solids.map(sl => sl.signal),
      texRects: solids.map(sl => sl.texRect ?? null),
      landmark,
      summary,
    };
  };
  const profiles = dilutionScenes.map(towerAProfile);
  expect(profiles[0]!.tags).toHaveLength(24);
  // Tower A must NOT bind denoiser per-cell grid texRects or invent a per-cell Tower A grid
  expect(profiles[0]!.texRects.every(r => r === null)).toBe(true);
  // Tower A summary must show genuine 4.19% exported summary, not 0.096% denoiser mean
  expect(profiles[0]!.landmark?.sublabel).toContain('4.19%');
  expect(profiles[0]!.tags[15]).toContain('4.19%');
  expect(profiles[0]!.summary?.value).toContain('4.19%');
  expect(profiles[0]!.tags[15]).not.toContain('0.09');
  // Identical frozen Tower A provenance, geometry and labels across all three arms reusing dilution_nope
  expect(profiles[1]).toEqual(profiles[0]);
  expect(profiles[2]).toEqual(profiles[0]);
  // Arm 2 & Arm 2 Opt2C share softmax_nope (23.69%), distinct from Arm 1 softmax_rope (24.63%)
  const arm2 = towerAProfile(buildMacro('arm2_nope'));
  const arm2Opt = towerAProfile(buildMacro('arm2_nope_option2c'));
  const arm1 = towerAProfile(buildMacro('arm1_rope'));
  expect(arm2Opt).toEqual(arm2);
  expect(arm2.landmark?.sublabel).toContain('23.69%');
  expect(arm1.landmark?.sublabel).toContain('24.63%');
  expect(arm1.tags[23]).not.toBe(profiles[0]!.tags[23]);
  // Denoiser sink must be explicitly labeled on Tower B / denoiser
  const arm3Scene = dilutionScenes[0]!;
  expect(arm3Scene.summaryMetrics.some(m => m.label.includes('Tower B') && m.label.toLowerCase().includes('sink'))).toBe(true);
  expect(arm3Scene.pickBoxes.find(p => p.partId === 'towerB_L15')?.semanticTag?.toLowerCase()).toContain('denoiser');
});

it('reuses Splicing RG32F atlas bytes and atlasKey across E1b companion visibility toggle (#68)', async () => {
  const traces = await loadTt209mTraces();
  const s = createTt209mSession({ activeArmId: 'arm3_dilution', compareArmId: 'arm1_rope', niahCondition: 'spliced_4x240', showE1bCompanion: false });
  const off = buildTt209mSpatialScene('splicing', s.getSpec(), s.getState(), traces);
  s.patchState({ showE1bCompanion: true });
  const on = buildTt209mSpatialScene('splicing', s.getSpec(), s.getState(), traces);
  // Visual sheet and metric toggle cleanly
  expect(on.sheetCount).toBe(off.sheetCount + 1);
  expect(off.summaryMetrics.some(m => m.label.includes('E1b 4×256'))).toBe(false);
  expect(on.summaryMetrics.some(m => m.label.includes('E1b 4×256'))).toBe(true);
  // Identical RG32F atlas key and payload => zero redundant texImage2D upload
  expect(on.atlasKey).toBe(off.atlasKey);
  expect(Buffer.from(on.atlas.data.buffer)).toEqual(Buffer.from(off.atlas.data.buffer));
  // Real condition or arm change MUST still change atlasKey
  s.patchState({ niahCondition: 'reordered_0to2' });
  expect(buildTt209mSpatialScene('splicing', s.getSpec(), s.getState(), traces).atlasKey).not.toBe(on.atlasKey);
  s.patchState({ niahCondition: 'spliced_4x240', activeArmId: 'case_b' });
  expect(buildTt209mSpatialScene('splicing', s.getSpec(), s.getState(), traces).atlasKey).not.toBe(on.atlasKey);
});

it('highlights the needle chunk, flow arc, pick labels, and landmark in original and reordered slots (#38)', async () => {
  const traces = await loadTt209mTraces();
  const s = createTt209mSession({ activeArmId: 'arm3_dilution', compareArmId: 'arm1_rope' });
  const orig = buildTt209mSpatialScene('splicing', s.getSpec(), { ...s.getState(), niahCondition: 'spliced_4x240' }, traces);
  const reord = buildTt209mSpatialScene('splicing', s.getSpec(), { ...s.getState(), niahCondition: 'reordered_0to2' }, traces);
  const chunkTags = (sc: typeof orig) => [0, 1, 2, 3].map(i => sc.pickBoxes.find(p => p.partId === 'chunk_' + i)!.semanticTag);
  expect(chunkTags(orig)).toEqual(['C0 · 0–239 · Needle', 'C1 · 240–479', 'C2 · 480–719', 'C3 · 720–959']);
  expect(chunkTags(reord)).toEqual(['C1 · 0–239', 'C2 · 240–479', 'C0 · 480–719 · Needle', 'C3 · 720–959']);
  const origLm = orig.landmarks.find(l => l.id === 'needle-mass')!;
  const reordLm = reord.landmarks.find(l => l.id === 'needle-mass')!;
  expect(origLm.label).toContain('189–203');
  expect(reordLm.label).toContain('669–683');
  expect(origLm.world[0]).toBeCloseTo(-5.5, 4);
  expect(reordLm.world[0]).toBeCloseTo(-5.5 + 2.87 * 2, 4);
  const origArrow = orig.paths.find(p => p.arrow)!;
  const reordArrow = reord.paths.find(p => p.arrow)!;
  expect(origArrow.points[0]![0]).toBeCloseTo(-5.5, 4);
  expect(reordArrow.points[0]![0]).toBeCloseTo(-5.5 + 2.87 * 2, 4);
});

it('aligns Macro L0, L15, L23 slab heights, texRect rows, pick labels, and unflipped floor slice (#39)', async () => {
  const traces = await loadTt209mTraces();
  const s = createTt209mSession({ activeArmId: 'arm3_dilution', selectedLayer: 15 });
  const sc = buildTt209mSpatialScene('macro', s.getSpec(), s.getState(), traces);
  const towerB = sc.solids.filter(sl => sl.center[0] > 0);
  expect(towerB).toHaveLength(24);
  expect(towerB[0]!.center[1]).toBeLessThan(towerB[15]!.center[1]);
  expect(towerB[15]!.center[1]).toBeLessThan(towerB[23]!.center[1]);
  for (const l of [0, 15, 23]) {
    const rowY = Math.round(towerB[l]!.texRect![1] * sc.atlas.height);
    expect(rowY).toBe(l);
    const box = sc.pickBoxes.find(p => p.partId === 'towerB_L' + l)!;
    expect(box.semanticTag).toContain('L' + l);
    expect((box.min[1] + box.max[1]) / 2).toBeCloseTo(towerB[l]!.center[1], 4);
  }
  const floorSlice = sc.sheets.find(sh => Math.abs(sh.center[1] - 0.055) < 1e-4 && Math.abs(sh.center[0]) < 1e-4)!;
  expect(Math.round(floorSlice.texRect![1] * sc.atlas.height)).toBe(15);
});

it('distinguishes matching vs differing rollback SHA-1 (#44) and RoPE null vs valid-zero cosine (#77)', async () => {
  const traces = await loadTt209mTraces();
  const s = createTt209mSession();
  const metric = (armId: (typeof ALL_ARM_IDS)[number], label: string, t = traces) =>
    buildTt209mSpatialScene('mbe_rollback', s.getSpec(), { ...s.getState(), activeArmId: armId }, t)
      .summaryMetrics.find(m => m.label === label)?.value;
  // Arm 1 RoPE and Arm 2 NoPE have equal before/after rollback SHA-1
  expect(metric('arm1_rope', 'Rollback SHA-1')).toBe('Equal');
  expect(metric('arm2_nope', 'Rollback SHA-1')).toBe('Equal');
  expect(metric('case_b', 'Rollback SHA-1')).toBe('Changed');
  expect(metric('case_b', 'Rollback tolerance')).toBe('PASS');
  // RoPE omits cosine strip (2 sheets), while a valid measured-zero cosine array keeps all 3 sheets
  const rope = buildTt209mSpatialScene('mbe_rollback', s.getSpec(), { ...s.getState(), activeArmId: 'arm1_rope' }, traces);
  expect(rope.sheetCount).toBe(2);
  expect(rope.summaryMetrics.find(m => m.label === 'Cosine')?.value).toContain('not applicable');
  const zeroCosTraces = structuredClone(traces);
  Reflect.set(zeroCosTraces.mbeBoundaryTrace.byArm.arm2_nope, 'slotCollisionCosine', Array(16).fill(0));
  const zeroCosScene = buildTt209mSpatialScene('mbe_rollback', s.getSpec(), { ...s.getState(), activeArmId: 'arm2_nope' }, zeroCosTraces);
  expect(zeroCosScene.sheetCount).toBe(3);
  expect(zeroCosScene.summaryMetrics.find(m => m.label === 'Cosine')?.value).toBe('Fixed −1 to +1');
});
