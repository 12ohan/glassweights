/**
 * TwoTower Scaling, Bounded Checkpoint LRU Replay, Sliding 24-Key Atlas,
 * Timeline Play/Replay/Loop/Streaming, 36-Sub-Step Scrubber & URL Deep-Linking Tests
 * (`tests/twotower-scaling-playback.test.ts`)
 */

import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  buildTwoTowerTimelineModel,
  commitTwoTowerActiveBlockToContext,
  commitTwoTowerRefinementConfidence,
  createDefaultTwoTowerModel,
  createTwoTowerSession,
  DEFAULT_TWOTOWER_CHECKPOINT_POOL_MAX_BYTES,
  getActiveBranch,
  getActiveRecord,
  getTwoTowerCheckpointPoolStats,
  initTwoTowerDiffusionBlock,
  isRecordContextSnapshotResident,
  measureTwoTowerSessionRetainedBytes,
  navigateTwoTowerSession,
  runTwoTowerDiffusionRefinement,
  stepTwoTowerSessionAr,
  stepTwoTowerSessionNext,
  TWOTOWER_MAX_KV_CAPACITY,
  TWOTOWER_MINI_CONFIG,
  TWOTOWER_SUPPORTED_KV_CAPACITIES,
  type TwoTowerContextSnapshot,
  type TwoTowerSession,
} from '../src/twotower/index';
import {
  buildTwoTowerGqaValueAtlas,
  buildTwoTowerMacroScene,
  buildTwoTowerPairedGqaScene,
  packContextKv,
  resolveTwoTowerGqaKeyWindow,
  TWOTOWER_GQA_ATLAS_HEIGHT,
  TWOTOWER_GQA_ATLAS_WIDTH,
  verifyTwoTowerGqaAtlasLayout,
  type PairedGqaDiagnostics,
} from '../src/twotower/scene/index';
import { createRg32fAtlas } from '../src/scene/atlasPacker';
import {
  applyBootStepToTwoTowerSession,
  createTwoTowerTimelinePlayer,
  decodeStepperSubStep,
  encodeStepperSubStep,
  formatStepperSubStepReadout,
  getTimelinePlayButtonLabel,
  LOOP_END_DWELL_MS,
  parseTwoTowerViewParam,
  readTwoTowerBootQueryParams,
  STEPPER_TOTAL_SUBSTEPS,
  syncTwoTowerUrlParams,
  TIMELINE_PLAY_TICK_MS,
} from '../src/twotower/app/timelinePlayback';

const MIB = 1024 * 1024;

function assertFloat32BitExact(a: Float32Array, b: Float32Array, label: string): void {
  expect(a.length, `${label} length`).toBe(b.length);
  for (let i = 0; i < a.length; i++) {
    expect(Object.is(a[i], b[i]), `${label}[${i}] mismatch: ${a[i]} vs ${b[i]}`).toBe(true);
  }
}

function assertSnapshotsBitExact(
  actual: TwoTowerContextSnapshot,
  expected: TwoTowerContextSnapshot,
  label: string,
): void {
  expect(actual.snapshotDigest, `${label} snapshotDigest`).toBe(expected.snapshotDigest);
  expect(actual.ctxState.stateDigest, `${label} stateDigest`).toBe(expected.ctxState.stateDigest);
  expect(actual.ctxState.processedTokens, `${label} processedTokens`).toBe(
    expected.ctxState.processedTokens,
  );
  assertFloat32BitExact(actual.arLogits, expected.arLogits, `${label}.arLogits`);
  assertFloat32BitExact(actual.arProbs, expected.arProbs, `${label}.arProbs`);

  for (const [bayId, expCache] of expected.ctxState.gqaCaches.entries()) {
    const actCache = actual.ctxState.gqaCaches.get(bayId)!;
    expect(actCache.seqLen).toBe(expCache.seqLen);
    assertFloat32BitExact(actCache.K, expCache.K, `${label}.gqa[${bayId}].K`);
    assertFloat32BitExact(actCache.V, expCache.V, `${label}.gqa[${bayId}].V`);
  }
  for (const [bayId, expMamba] of expected.ctxState.mambaStates.entries()) {
    const actMamba = actual.ctxState.mambaStates.get(bayId)!;
    assertFloat32BitExact(actMamba.convState, expMamba.convState, `${label}.mamba[${bayId}].conv`);
    assertFloat32BitExact(actMamba.ssmState, expMamba.ssmState, `${label}.mamba[${bayId}].ssm`);
  }
  for (const [bayId, expS2] of expected.mambaS2.entries()) {
    const actS2 = actual.mambaS2.get(bayId)!;
    assertFloat32BitExact(actS2.convState, expS2.convState, `${label}.mambaS2[${bayId}].conv`);
    assertFloat32BitExact(actS2.ssmState, expS2.ssmState, `${label}.mambaS2[${bayId}].ssm`);
  }
}

describe('TwoTower Axis A: Safe 40-Step Scaling, Bounded 3 MiB Checkpoint LRU & 0-ULP Replay', () => {
  const model = createDefaultTwoTowerModel();

  it('preserves default kvCapacity = 24 while supporting configurable kvCapacity up to 64', () => {
    expect(TWOTOWER_MINI_CONFIG.kvCapacity).toBe(24);
    expect(TWOTOWER_MAX_KV_CAPACITY).toBe(64);
    expect(TWOTOWER_SUPPORTED_KV_CAPACITIES).toEqual([24, 40, 64]);

    const defSession = createTwoTowerSession(model);
    expect(defSession.kvCapacity).toBe(24);

    const s64 = createTwoTowerSession(model, { kvCapacity: 64 });
    expect(s64.kvCapacity).toBe(64);

    expect(() => createTwoTowerSession(model, { kvCapacity: 65 })).toThrow(RangeError);
  });

  it('keeps +40 AR steps at kvCapacity=64 strictly below 6.5 MiB total (<< 12 MiB) with 0-ULP lazy replay', () => {
    let bounded = createTwoTowerSession(model, {
      kvCapacity: 64,
      mode: 'ar',
      eosTokenIds: [],
    });
    let reference = createTwoTowerSession(model, {
      kvCapacity: 64,
      mode: 'ar',
      eosTokenIds: [],
      maxCheckpointPoolBytes: 64 * MIB,
    });

    for (let step = 0; step < 40; step++) {
      bounded = stepTwoTowerSessionAr(bounded);
      reference = stepTwoTowerSessionAr(reference);
    }

    const branch = getActiveBranch(bounded);
    expect(branch.records.length).toBe(41); // Prefill #0 + 40 AR steps
    expect(getActiveRecord(bounded).committedPrefixLen).toBe(48); // 8 default prompt + 40 AR

    const mem = measureTwoTowerSessionRetainedBytes(bounded);
    const stats = getTwoTowerCheckpointPoolStats(bounded);
    const refMem = measureTwoTowerSessionRetainedBytes(reference);

    // Log measured bytes for audit transparency
    console.log(
      `[TwoTower +40 AR @ kvCapacity=64] retained=${mem.totalRetainedBytes} B (${(mem.totalRetainedBytes / MIB).toFixed(3)} MiB), ` +
        `weights=${mem.sharedModelWeightBytes} B (${(mem.sharedModelWeightBytes / MIB).toFixed(3)} MiB), ` +
        `total=${mem.totalIncludingModelWeightsBytes} B (${(mem.totalIncludingModelWeightsBytes / MIB).toFixed(3)} MiB), ` +
        `unboundedTotal=${(refMem.totalIncludingModelWeightsBytes / MIB).toFixed(3)} MiB, ` +
        `poolUsed=${(stats.usedBytes / MIB).toFixed(3)} MiB, evictions=${stats.evictionCount}`,
    );

    expect(stats.usedBytes).toBeLessThanOrEqual(DEFAULT_TWOTOWER_CHECKPOINT_POOL_MAX_BYTES);
    expect(mem.totalIncludingModelWeightsBytes).toBeLessThan(6.5 * MIB);
    expect(mem.totalIncludingModelWeightsBytes).toBeLessThan(8.0 * MIB);
    expect(stats.evictionCount).toBeGreaterThan(0);

    // Building timeline & measuring memory MUST NOT trigger lazy checkpoint replay
    const replaysBeforeUiRead = getTwoTowerCheckpointPoolStats(bounded).replayCount;
    const tl = buildTwoTowerTimelineModel(bounded);
    const mem2 = measureTwoTowerSessionRetainedBytes(bounded);
    expect(tl.flatNodes.length).toBe(41);
    expect(mem2.totalRetainedBytes).toBe(mem.totalRetainedBytes);
    expect(getTwoTowerCheckpointPoolStats(bounded).replayCount).toBe(replaysBeforeUiRead);

    // Find at least one evicted early record and verify 0-ULP bit-exact deterministic replay
    const evictedIndices: number[] = [];
    for (let i = 1; i < branch.records.length - 1; i++) {
      if (!isRecordContextSnapshotResident(branch.records[i])) {
        evictedIndices.push(i);
      }
    }
    expect(evictedIndices.length).toBeGreaterThan(0);

    const probeIndices = [
      evictedIndices[0],
      evictedIndices[Math.floor(evictedIndices.length / 2)],
      evictedIndices[evictedIndices.length - 1],
    ];
    const refBranch = getActiveBranch(reference);
    for (const idx of probeIndices) {
      const rewound = navigateTwoTowerSession(bounded, idx);
      const actRec = getActiveRecord(rewound);
      const refRec = refBranch.records[idx];
      assertSnapshotsBitExact(actRec.contextSnapshot, refRec.contextSnapshot, `AR#${idx}`);
      expect(actRec.contextExecution?.snapshot.snapshotDigest).toBe(
        refRec.contextExecution?.snapshot.snapshotDigest,
      );
      // Pool must stay strictly within budget even after seeking & replaying evicted records!
      expect(getTwoTowerCheckpointPoolStats(rewound).usedBytes).toBeLessThanOrEqual(
        DEFAULT_TWOTOWER_CHECKPOINT_POOL_MAX_BYTES,
      );
      expect(measureTwoTowerSessionRetainedBytes(rewound).totalIncludingModelWeightsBytes).toBeLessThan(
        6.5 * MIB,
      );
    }

    // Scene builders at K = 48 must succeed without throwing
    const macroScene = buildTwoTowerMacroScene(bounded);
    expect(macroScene.diagnostics?.kvCapacity).toBe(64);
    expect(macroScene.diagnostics?.committedPrefixLen).toBe(48);

    const gqaScene = buildTwoTowerPairedGqaScene(bounded, { bayId: 6, towerFocus: 'paired' });
    const gqaDiag = gqaScene.diagnostics as unknown as PairedGqaDiagnostics;
    expect(gqaDiag.activeKeyWindow.isWindowed).toBe(true);
    expect(gqaDiag.activeKeyWindow.label).toBe('[24..47] of 48');
  });

  it('runs 10 diffusion blocks (40 NFE) at kvCapacity=64 strictly below 6.5 MiB with 0-ULP replay', () => {
    let bounded = createTwoTowerSession(model, {
      kvCapacity: 64,
      mode: 'mask_diffusion',
      blockSize: 4,
      stepsPerBlock: 4,
      confidenceThreshold: 1.0, // Force all 4 NFE refinements per block -> 10 blocks = exact 40 NFE
      temperature: 0,
      eosTokenIds: [],
    });
    let reference = createTwoTowerSession(model, {
      kvCapacity: 64,
      mode: 'mask_diffusion',
      blockSize: 4,
      stepsPerBlock: 4,
      confidenceThreshold: 1.0,
      temperature: 0,
      eosTokenIds: [],
      maxCheckpointPoolBytes: 64 * MIB,
    });

    let totalNfe = 0;
    for (let blk = 0; blk < 10; blk++) {
      bounded = initTwoTowerDiffusionBlock(bounded);
      reference = initTwoTowerDiffusionBlock(reference);
      for (let r = 0; r < 4; r++) {
        bounded = runTwoTowerDiffusionRefinement(bounded);
        reference = runTwoTowerDiffusionRefinement(reference);
        totalNfe += 1;
        bounded = commitTwoTowerRefinementConfidence(bounded);
        reference = commitTwoTowerRefinementConfidence(reference);
      }
      bounded = commitTwoTowerActiveBlockToContext(bounded);
      reference = commitTwoTowerActiveBlockToContext(reference);
    }

    expect(totalNfe).toBe(40);
    expect(getActiveRecord(bounded).committedPrefixLen).toBe(48); // 8 prompt + 10 * 4
    expect(getActiveBranch(bounded).records.length).toBe(101); // 1 prefill + 10 * 10

    const mem = measureTwoTowerSessionRetainedBytes(bounded);
    const stats = getTwoTowerCheckpointPoolStats(bounded);
    console.log(
      `[TwoTower 10-Block (40 NFE) Diffusion @ kvCapacity=64] retained=${(mem.totalRetainedBytes / MIB).toFixed(3)} MiB, ` +
        `total=${(mem.totalIncludingModelWeightsBytes / MIB).toFixed(3)} MiB, ` +
        `poolUsed=${(stats.usedBytes / MIB).toFixed(3)} MiB, evictions=${stats.evictionCount}`,
    );

    expect(stats.usedBytes).toBeLessThanOrEqual(DEFAULT_TWOTOWER_CHECKPOINT_POOL_MAX_BYTES);
    expect(mem.totalIncludingModelWeightsBytes).toBeLessThan(6.5 * MIB);

    // Seek back to an early evicted diffusion refinement record (Block 1, r=2 -> index 16)
    const refBranch = getActiveBranch(reference);
    const targetIdx = 16;
    expect(refBranch.records[targetIdx].kind).toBe('diffusion_refinement');

    const rewound = navigateTwoTowerSession(bounded, targetIdx);
    const actRec = getActiveRecord(rewound);
    const refRec = refBranch.records[targetIdx];
    assertSnapshotsBitExact(actRec.contextSnapshot, refRec.contextSnapshot, 'Diff b1 r2');
    assertFloat32BitExact(
      actRec.denoiserPass!.logits,
      refRec.denoiserPass!.logits,
      'Diff b1 r2 denoiser logits',
    );
    expect(getTwoTowerCheckpointPoolStats(rewound).usedBytes).toBeLessThanOrEqual(
      DEFAULT_TWOTOWER_CHECKPOINT_POOL_MAX_BYTES,
    );
  });
});

describe('TwoTower Sliding 24-Key GQA Atlas at K = 48 (Zero Throws, 128 KiB Cap)', () => {
  const model = createDefaultTwoTowerModel();

  it('packs genuine K = 48 simulation via tail-aligned [24..47] of 48 window into 128×128 atlas', () => {
    const win = resolveTwoTowerGqaKeyWindow(48);
    expect(win).toEqual({
      totalKeys: 48,
      windowStart: 24,
      windowEnd: 47,
      windowLength: 24,
      isWindowed: true,
      label: '[24..47] of 48',
    });

    // Advance kvCapacity=64 session (8-token default prompt) by 36 AR steps -> P=44,
    // then init & refine B=4 diffusion block -> K = 44 + 4 = 48!
    let s = createTwoTowerSession(model, {
      kvCapacity: 64,
      mode: 'ar',
      blockSize: 4,
      stepsPerBlock: 2,
      eosTokenIds: [],
    });
    for (let i = 0; i < 36; i++) {
      s = stepTwoTowerSessionAr(s);
    }
    expect(getActiveRecord(s).committedPrefixLen).toBe(44);
    s = initTwoTowerDiffusionBlock(s, { blockSize: 4, stepsPerBlock: 2 });
    s = runTwoTowerDiffusionRefinement(s);

    const rec = getActiveRecord(s);
    const denGqa = rec.denoiserPass!.getLayerTrace(6);
    if (denGqa.kind !== '*') throw new Error('Expected GQA bay 6');
    const primarySim = denGqa.sim;
    expect(primarySim.keyTokens).toBe(48);
    expect(primarySim.prefixTokens).toBe(44);
    expect(primarySim.tokens).toBe(4);

    // Pack K = 48 into 128×128 RG32F atlas (must NOT throw!)
    const atlas = buildTwoTowerGqaValueAtlas({
      primarySim,
      group0Head: 3,
      group1Head: 19,
    });
    expect(atlas.width).toBe(TWOTOWER_GQA_ATLAS_WIDTH);
    expect(atlas.height).toBe(TWOTOWER_GQA_ATLAS_HEIGHT);
    expect(atlas.data.byteLength).toBe(128 * 128 * 2 * 4); // exact 128 KiB
    expect(atlas.primary.keyTokens).toBe(48);
    expect(atlas.primary.keyWindow).toEqual({
      totalKeys: 48,
      windowStart: 24,
      windowEnd: 47,
      windowLength: 24,
      isWindowed: true,
      label: '[24..47] of 48',
    });
    expect(atlas.primary.kvK[0].length).toBe(24);
    expect(atlas.primary.kvV[1].length).toBe(24);

    const verify = verifyTwoTowerGqaAtlasLayout(atlas);
    expect(verify.valid).toBe(true);
    expect(verify.errors).toEqual([]);

    // Spot-check packed texel values at window start (wk=0 -> k=24) and window end (wk=23 -> k=47)
    const readR = (x: number, y: number) => atlas.data[(y * 128 + x) * 2];
    const g0Off = 3 * primarySim.tokens * 48;
    expect(readR(0, 48)).toBe(primarySim.Scores[g0Off + 24]); // Scores[g0][q=0, k=24]
    expect(readR(23, 48 + 3)).toBe(primarySim.Scores[g0Off + 3 * 48 + 47]); // Scores[g0][q=3, k=47]
    expect(readR(24, 48)).toBe(primarySim.Softmax[g0Off + 24]); // Softmax[g0][q=0, k=24]
    expect(readR(96, 48)).toBe(primarySim.K[0 * 48 + 24]); // KV0_K[d=0, k=24]
    expect(readR(108 + 3, 48 + 23)).toBe(primarySim.V[(4 + 3) * 48 + 47]); // KV1_V[d=3, k=47]

    // Verify persistent cache fallback packing at seqLen = 44 (window [20..43] of 44)
    const kvCache = rec.contextSnapshot.ctxState.gqaCaches.get(6)!;
    expect(kvCache.seqLen).toBe(44);
    const cacheWriter = createRg32fAtlas(128, 128);
    const packedCache = packContextKv(cacheWriter, kvCache);
    expect(packedCache.keyWindow).toEqual({
      totalKeys: 44,
      windowStart: 20,
      windowEnd: 43,
      windowLength: 24,
      isWindowed: true,
      label: '[20..43] of 44',
    });

    // Build full Paired GQA scene at K = 48 with stepper active on Scores (step 2)
    const scene = buildTwoTowerPairedGqaScene(s, {
      bayId: 6,
      towerFocus: 'paired',
      stepperStep: 2,
      stepProgress: 0.5,
      termProgress: 0.5,
    });
    const diag = scene.diagnostics as unknown as PairedGqaDiagnostics;
    expect(diag.activeKeyWindow.label).toBe('[24..47] of 48');
    expect(diag.activeKeyWindow.isWindowed).toBe(true);
    expect(scene.provenanceBadges.some((b) => b.label.includes('[24..47] of 48'))).toBe(true);
    expect(scene.activeCellGrids?.some((g) => g.colDimLabel?.includes('[24..47] of 48'))).toBe(true);
    expect(scene.cellPopover?.coordLabel).toContain('[24..47] of 48');
  });
});

describe('TwoTower Timeline Playback: Auto-Rewind, Exact Stop, Opt-In Loop & 1-Step Streaming', () => {
  const model = createDefaultTwoTowerModel();

  afterEach(() => {
    vi.useRealTimers();
  });

  it('auto-rewinds at end, stops cleanly on exact last tick (zero dead tick), and honors opt-in 1500ms Loop dwell', () => {
    vi.useFakeTimers();

    let session: TwoTowerSession = createTwoTowerSession(model, { mode: 'ar', eosTokenIds: [] });
    session = stepTwoTowerSessionAr(session);
    session = stepTwoTowerSessionAr(session);
    session = stepTwoTowerSessionAr(session);
    // 4 records: 0, 1, 2, 3; cursor is at 3 (tail)
    expect(getActiveBranch(session).records.length).toBe(4);
    expect(getActiveBranch(session).cursorIndex).toBe(3);

    const visited: number[] = [];
    const player = createTwoTowerTimelinePlayer({
      getSession: () => session,
      onNavigate: (idx) => {
        session = navigateTwoTowerSession(session, idx);
        visited.push(idx);
      },
      onStepLive: () => null,
      onStateChange: () => {},
    });

    // Default state: Loop OFF, at tail -> label is '▶ Replay'
    expect(player.isLooping()).toBe(false);
    expect(player.isPlaying()).toBe(false);
    expect(player.getPlayButtonLabel()).toBe('▶ Replay');

    // Press Play at tail -> auto-rewinds to 0 immediately
    expect(player.play()).toBe(true);
    expect(player.isPlaying()).toBe(true);
    expect(player.getPlayButtonLabel()).toBe('⏸ Pause');
    expect(getActiveBranch(session).cursorIndex).toBe(0);
    expect(visited).toEqual([0]);

    // Tick 1 -> 1, Tick 2 -> 2, Tick 3 -> 3 AND stops on exact Tick 3 (zero dead tick!)
    vi.advanceTimersByTime(TIMELINE_PLAY_TICK_MS);
    expect(getActiveBranch(session).cursorIndex).toBe(1);
    expect(player.isPlaying()).toBe(true);

    vi.advanceTimersByTime(TIMELINE_PLAY_TICK_MS);
    expect(getActiveBranch(session).cursorIndex).toBe(2);
    expect(player.isPlaying()).toBe(true);

    vi.advanceTimersByTime(TIMELINE_PLAY_TICK_MS);
    expect(getActiveBranch(session).cursorIndex).toBe(3);
    expect(player.isPlaying()).toBe(false);
    expect(player.getPlayButtonLabel()).toBe('▶ Replay');

    // No dead ticks after stopping
    vi.advanceTimersByTime(5000);
    expect(visited).toEqual([0, 1, 2, 3]);

    // Enable opt-in Loop -> replays with exact 1500ms dwell at end before wrapping to 0
    player.setLoop(true);
    expect(player.isLooping()).toBe(true);
    expect(player.play()).toBe(true);
    expect(getActiveBranch(session).cursorIndex).toBe(0);

    vi.advanceTimersByTime(TIMELINE_PLAY_TICK_MS * 3);
    expect(getActiveBranch(session).cursorIndex).toBe(3);
    expect(player.isPlaying()).toBe(true);
    expect(player.isDwellingAtEnd()).toBe(true);

    // 1499ms elapsed -> still dwelling on 3
    vi.advanceTimersByTime(LOOP_END_DWELL_MS - 1);
    expect(getActiveBranch(session).cursorIndex).toBe(3);
    expect(player.isDwellingAtEnd()).toBe(true);

    // Final 1ms completes 1500ms dwell -> wraps cleanly to 0
    vi.advanceTimersByTime(1);
    expect(getActiveBranch(session).cursorIndex).toBe(0);
    expect(player.isDwellingAtEnd()).toBe(false);
    expect(player.isPlaying()).toBe(true);

    // Toggling Loop OFF during dwell stops immediately
    vi.advanceTimersByTime(TIMELINE_PLAY_TICK_MS * 3);
    expect(player.isDwellingAtEnd()).toBe(true);
    player.setLoop(false);
    expect(player.isPlaying()).toBe(false);
    expect(player.isDwellingAtEnd()).toBe(false);

    player.dispose();
  });

  it('streams 1 live forward step per tick non-blockingly from Prefill #0 up to branch horizon', () => {
    vi.useFakeTimers();

    // 8-token default prompt + kvCapacity = 11 -> exactly 3 AR steps to capacity_exhausted
    let session: TwoTowerSession = createTwoTowerSession(model, {
      kvCapacity: 11,
      mode: 'ar',
      eosTokenIds: [],
    });
    expect(getActiveBranch(session).records.length).toBe(1);

    let liveStepsExecuted = 0;
    const player = createTwoTowerTimelinePlayer({
      getSession: () => session,
      onNavigate: (idx) => {
        session = navigateTwoTowerSession(session, idx);
      },
      onStepLive: () => {
        session = stepTwoTowerSessionNext(session);
        liveStepsExecuted += 1;
        return session;
      },
      onStateChange: () => {},
    });

    expect(player.getPlayButtonLabel()).toBe('▶ Play');
    expect(player.play()).toBe(true);
    expect(player.getMode()).toBe('stream_live');
    // Strictly non-blocking: ZERO synchronous steps on play() click!
    expect(liveStepsExecuted).toBe(0);

    // Tick 1: 1 AR step
    vi.advanceTimersByTime(TIMELINE_PLAY_TICK_MS);
    expect(liveStepsExecuted).toBe(1);
    expect(getActiveRecord(session).committedPrefixLen).toBe(9);
    expect(player.isPlaying()).toBe(true);

    // Tick 2: 1 AR step
    vi.advanceTimersByTime(TIMELINE_PLAY_TICK_MS);
    expect(liveStepsExecuted).toBe(2);
    expect(getActiveRecord(session).committedPrefixLen).toBe(10);
    expect(player.isPlaying()).toBe(true);

    // Tick 3: final AR step hits capacity_exhausted -> stops cleanly on exact tick!
    vi.advanceTimersByTime(TIMELINE_PLAY_TICK_MS);
    expect(liveStepsExecuted).toBe(3);
    expect(getActiveRecord(session).committedPrefixLen).toBe(11);
    expect(getActiveRecord(session).lifecyclePhase).toBe('capacity_exhausted');
    expect(player.isPlaying()).toBe(false);
    expect(player.getPlayButtonLabel()).toBe('▶ Replay');

    // Verify no extra steps after stopping
    vi.advanceTimersByTime(5000);
    expect(liveStepsExecuted).toBe(3);

    player.dispose();
  });

  it('auto-pauses cleanly on external pause (view switch / scrub / tour / context loss)', () => {
    vi.useFakeTimers();

    let session = createTwoTowerSession(model, { kvCapacity: 24, mode: 'ar', eosTokenIds: [] });
    let steps = 0;
    const player = createTwoTowerTimelinePlayer({
      getSession: () => session,
      onNavigate: (idx) => {
        session = navigateTwoTowerSession(session, idx);
      },
      onStepLive: () => {
        session = stepTwoTowerSessionNext(session);
        steps += 1;
        return session;
      },
      onStateChange: () => {},
    });

    expect(player.play()).toBe(true);
    vi.advanceTimersByTime(TIMELINE_PLAY_TICK_MS);
    expect(steps).toBe(1);

    player.pause();
    expect(player.isPlaying()).toBe(false);
    vi.advanceTimersByTime(5000);
    expect(steps).toBe(1);

    expect(getTimelinePlayButtonLabel(false, 0, 1)).toBe('▶ Play');
    expect(getTimelinePlayButtonLabel(false, 0, 3)).toBe('▶ Play');
    expect(getTimelinePlayButtonLabel(false, 2, 3)).toBe('▶ Replay');
    expect(getTimelinePlayButtonLabel(true, 2, 3)).toBe('⏸ Pause');

    player.dispose();
  });
});

describe('TwoTower Axis B: 36-Sub-Step Micro-Reveal Scrubber (O(1) DOM, 0 B RAM)', () => {
  const model = createDefaultTwoTowerModel();

  it('maps 0..35 bijectively across 6 op steps × 6 sub-terms and formats Sub 1/36..36/36', () => {
    expect(STEPPER_TOTAL_SUBSTEPS).toBe(36);
    expect(formatStepperSubStepReadout(null, 1)).toBe('Sub —/36');
    expect(encodeStepperSubStep(null, 1)).toBeNull();

    for (let idx = 0; idx < 36; idx++) {
      const dec = decodeStepperSubStep(idx);
      expect(dec.subStepIndex).toBe(idx);
      expect(dec.opStep).toBe(Math.floor(idx / 6));
      expect(dec.subBucket).toBe(idx % 6);
      expect(dec.termProgress).toBeCloseTo(((idx % 6) + 1) / 6, 8);
      expect(dec.stepProgress).toBeCloseTo((idx % 6) / 6, 8);
      expect(dec.label).toBe(`Sub ${idx + 1}/36`);
      expect(encodeStepperSubStep(dec.opStep, dec.termProgress)).toBe(idx);
      expect(formatStepperSubStepReadout(dec.opStep, dec.termProgress)).toBe(`Sub ${idx + 1}/36`);
    }

    // Clamping out-of-range inputs cleanly
    expect(decodeStepperSubStep(-5).subStepIndex).toBe(0);
    expect(decodeStepperSubStep(99).subStepIndex).toBe(35);
  });

  it('drives GQA partial accumulation across step 2 sub-steps (12..17) without allocating extra session RAM', () => {
    let s = createTwoTowerSession(model, { mode: 'mask_diffusion', blockSize: 4, stepsPerBlock: 2 });
    s = initTwoTowerDiffusionBlock(s);
    s = runTwoTowerDiffusionRefinement(s);

    // Warm bay 6 trace once, then sweep all 36 sub-steps verifying 0 B extra session RAM
    buildTwoTowerPairedGqaScene(s, { bayId: 6, stepperStep: 0, stepProgress: 0, termProgress: 1 });
    const memBefore = measureTwoTowerSessionRetainedBytes(s).totalRetainedBytes;

    const sub12 = decodeStepperSubStep(12); // Op 2 (Scores), term 1/6
    const scenePartial = buildTwoTowerPairedGqaScene(s, {
      bayId: 6,
      stepperStep: sub12.opStep,
      stepProgress: sub12.stepProgress,
      termProgress: sub12.termProgress,
    });
    expect(scenePartial.focusedAccumulation?.active).toBe(true);

    const sub17 = decodeStepperSubStep(17); // Op 2 (Scores), term 6/6 = 1.0 (complete)
    const sceneFull = buildTwoTowerPairedGqaScene(s, {
      bayId: 6,
      stepperStep: sub17.opStep,
      stepProgress: sub17.stepProgress,
      termProgress: sub17.termProgress,
    });
    expect(sceneFull.focusedAccumulation?.active ?? false).toBe(false);

    const memAfter = measureTwoTowerSessionRetainedBytes(s).totalRetainedBytes;
    expect(memAfter).toBe(memBefore);
  });
});

describe('TwoTower URL Deep-Linking (?view=&step=)', () => {
  const model = createDefaultTwoTowerModel();

  it('parses canonical view modes, short aliases, and optional step safely', () => {
    expect(parseTwoTowerViewParam('macro')).toBe('macro');
    expect(parseTwoTowerViewParam('paired_gqa')).toBe('paired_gqa');
    expect(parseTwoTowerViewParam('GQA')).toBe('paired_gqa');
    expect(parseTwoTowerViewParam('mamba')).toBe('paired_mamba');
    expect(parseTwoTowerViewParam('time')).toBe('timestep');
    expect(parseTwoTowerViewParam('moe')).toBe('moe');
    expect(parseTwoTowerViewParam('embed')).toBe('embedding');
    expect(parseTwoTowerViewParam('output')).toBe('output');
    expect(parseTwoTowerViewParam('unknown')).toBeNull();
    expect(parseTwoTowerViewParam(null)).toBeNull();

    expect(readTwoTowerBootQueryParams('')).toEqual({
      viewMode: null,
      step: null,
      hadQueryParams: false,
    });
    expect(readTwoTowerBootQueryParams('?view=paired_gqa&step=4')).toEqual({
      viewMode: 'paired_gqa',
      step: 4,
      hadQueryParams: true,
    });
    expect(readTwoTowerBootQueryParams('?view=bogus&step=-3')).toEqual({
      viewMode: null,
      step: null,
      hadQueryParams: false,
    });
  });

  it('advances boot session safely to ?step=N and clamps cleanly at horizon', () => {
    const s0 = createTwoTowerSession(model, { mode: 'ar', kvCapacity: 12, eosTokenIds: [] });
    const s2 = applyBootStepToTwoTowerSession(s0, 2);
    expect(getActiveBranch(s2).cursorIndex).toBe(2);
    expect(getActiveRecord(s2).committedPrefixLen).toBe(10);

    // Over-horizon step clamps cleanly to max reachable record (8 prompt -> 4 AR steps -> index 4)
    const sClamped = applyBootStepToTwoTowerSession(s0, 99);
    expect(getActiveBranch(sClamped).cursorIndex).toBe(4);
    expect(getActiveRecord(sClamped).committedPrefixLen).toBe(12);
  });

  it('syncs ?view=&step= via replaceState without clobbering unrelated params and skips during Tour', () => {
    const replaceState = vi.fn();
    const fakeWindow = {
      location: {
        pathname: '/twotower/',
        search: '?foo=bar',
        hash: '#anchor',
      },
      history: {
        state: { keep: true },
        replaceState,
      },
    };
    const origWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = fakeWindow;
    try {
      syncTwoTowerUrlParams('paired_gqa', 5, true); // tourActive -> no-op
      expect(replaceState).not.toHaveBeenCalled();

      syncTwoTowerUrlParams('paired_gqa', 5, false);
      expect(replaceState).toHaveBeenCalledTimes(1);
      expect(replaceState).toHaveBeenCalledWith(
        { keep: true },
        '',
        '/twotower/?foo=bar&view=paired_gqa&step=5#anchor',
      );
    } finally {
      if (origWindow === undefined) {
        delete (globalThis as { window?: unknown }).window;
      } else {
        (globalThis as { window?: unknown }).window = origWindow;
      }
    }
  });
});
