import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it, vi } from 'vitest';

import {
  createDefaultDiffusionModel,
  createDiffusionSession,
  DEFAULT_DIFFUSION_SESSION_BOUNDS,
  DIFFUSION_HORIZON_PRESETS,
  DIFFUSION_MAX_KV_CAPACITY,
  DIFFUSION_MINI_CONFIG,
  verifyKvSnapshotIntegrity,
} from '../src/diffusion';
import {
  advanceSwigluReveal,
  createCutawayStepperPlaybackController,
  createTimelinePlaybackController,
  DIFFUSION_STEPPER_TICK_MS,
  DIFFUSION_SWIGLU_REVEAL_CYCLE_MS,
  DIFFUSION_TIMELINE_TICK_MS,
  formatSubStepLabel,
  formatTimelinePlayButtonLabel,
  parseDiffusionViewQuery,
  resolveSwigluRevealPlayStart,
  resolveTimelinePlayButtonKind,
  syncDiffusionViewQuery,
  type PlaybackTimerApi,
  type TimerHandle,
} from '../src/diffusion/app/playbackController';
import {
  buildDiffusionGqaRopeAtlas,
  buildDiffusionSpatialScene,
  DEFAULT_DIFFUSION_FOCUS_STATE,
  DIFFUSION_GQA_ATLAS_HEIGHT,
  DIFFUSION_GQA_ATLAS_WIDTH,
  DIFFUSION_GQA_MAX_KEY,
  DIFFUSION_MICRO_SUBSTEP_COUNT,
  getPhaseSubStepRange,
  mapSubStepToPhase,
  pickHitToDiffusionCell,
  resolveDiffusionSessionContext,
  validateSceneGeometryFinite,
  type DiffusionFocusState,
} from '../src/diffusion/scene';
import type { Vec3 } from '../src/model/spec';
import { normalize3, sub3 } from '../src/render/camera';
import { pickMacroBay, type PickBox, type Ray } from '../src/render/pick';
import { localToWorldOnFrame } from '../src/render/sheetFrame';
import {
  SHEET_REVEAL_FLOATS,
  SHEET_REVEAL_NONE,
  SHEET_REVEAL_ROW_MAJOR,
} from '../src/render/sheets';
import { LOOP_END_DWELL_MS, watchDevicePixelRatio } from '../src/shared/playback';

interface ScheduledTimer {
  readonly id: number;
  readonly delayMs: number;
  readonly callback: () => void;
  cleared: boolean;
}

function createFakeTimerApi(): {
  readonly api: PlaybackTimerApi;
  readonly scheduled: ScheduledTimer[];
  pending(): ScheduledTimer[];
  fireNext(): ScheduledTimer | null;
} {
  let nextId = 1;
  const scheduled: ScheduledTimer[] = [];
  const api: PlaybackTimerApi = {
    setTimeout(callback, delayMs) {
      const entry: ScheduledTimer = {
        id: nextId++,
        delayMs,
        callback,
        cleared: false,
      };
      scheduled.push(entry);
      return entry.id as unknown as TimerHandle;
    },
    clearTimeout(handle) {
      const numeric = handle as unknown as number;
      const found = scheduled.find((t) => t.id === numeric);
      if (found) found.cleared = true;
    },
  };
  const pending = () => scheduled.filter((t) => !t.cleared);
  const fireNext = (): ScheduledTimer | null => {
    const next = pending()[0] ?? null;
    if (!next) return null;
    next.cleared = true;
    next.callback();
    return next;
  };
  return { api, scheduled, pending, fireNext };
}

function readAtlasTexel(
  data: Float32Array,
  width: number,
  x: number,
  y: number,
): readonly [number, number] {
  const idx = (y * width + x) * 2;
  return [data[idx]!, data[idx + 1]!];
}

function makeDirectRayAtBoxCell(
  box: PickBox,
  row: number,
  col: number,
  distance = 4.0,
): Ray {
  const cols = Math.max(1, box.gridCols ?? 1);
  const rows = Math.max(1, box.gridRows ?? 1);
  const lx = -0.5 + (col + 0.5) / cols;
  const lz = -0.5 + (row + 0.5) / rows;
  const target = localToWorldOnFrame(box.frame!, lx, 0.5, lz);
  const origin: Vec3 = [
    target[0] + box.frame!.axisN[0] * distance,
    target[1] + box.frame!.axisN[1] * distance,
    target[2] + box.frame!.axisN[2] * distance,
  ];
  return {
    origin,
    direction: normalize3(sub3(target, origin)),
  };
}

describe('Diffusion Playback, Cutaway 36-Sub-Step, Axis A Scaling & Tail-Windowed GQA Atlas', () => {
  const model = createDefaultDiffusionModel();

  describe('1. Timeline Play / Replay / Pause, Opt-In Loop & 1-Step-Per-Tick Streaming', () => {
    it('resolves Play / Replay / Pause button kinds and labels cleanly', () => {
      expect(resolveTimelinePlayButtonKind(true, 5, 2)).toBe('pause');
      expect(resolveTimelinePlayButtonKind(false, 1, 0)).toBe('play');
      expect(resolveTimelinePlayButtonKind(false, 5, 0)).toBe('play');
      expect(resolveTimelinePlayButtonKind(false, 5, 4)).toBe('replay');

      expect(formatTimelinePlayButtonLabel('play')).toBe('▶ Play');
      expect(formatTimelinePlayButtonLabel('replay')).toBe('▶ Replay');
      expect(formatTimelinePlayButtonLabel('pause')).toBe('⏸ Pause');
    });

    it('auto-rewinds at tip, advances 1 record per tick, and stops on the exact final tick (zero dead tick) when Loop is OFF', () => {
      const timers = createFakeTimerApi();
      let curIdx = 3; // at tip of 4-record branch [0, 1, 2, 3]
      const visited: number[] = [];
      let stateChanges = 0;

      const ctrl = createTimelinePlaybackController(
        {
          getBranchSnapshot: () => ({
            recordCount: 4,
            activeIndex: curIdx,
            isTerminal: false,
            isReadOnly: false,
          }),
          seekToIndex(index) {
            curIdx = index;
            visited.push(index);
          },
          executeLiveStep: () => false,
          onStateChange() {
            stateChanges++;
          },
        },
        { timers: timers.api },
      );

      expect(ctrl.isLoopEnabled()).toBe(false);
      expect(ctrl.isPlaying()).toBe(false);

      // Start at tip -> immediately auto-rewinds to 0
      ctrl.play();
      expect(ctrl.isPlaying()).toBe(true);
      expect(curIdx).toBe(0);
      expect(visited).toEqual([0]);
      expect(timers.pending()).toHaveLength(1);
      expect(timers.pending()[0]!.delayMs).toBe(DIFFUSION_TIMELINE_TICK_MS);

      // Tick 1 -> idx 1
      timers.fireNext();
      expect(curIdx).toBe(1);
      expect(ctrl.isPlaying()).toBe(true);
      expect(timers.pending()).toHaveLength(1);

      // Tick 2 -> idx 2
      timers.fireNext();
      expect(curIdx).toBe(2);
      expect(ctrl.isPlaying()).toBe(true);
      expect(timers.pending()).toHaveLength(1);

      // Tick 3 -> idx 3 (final record): stops on THIS EXACT TICK, ZERO dead tick!
      timers.fireNext();
      expect(curIdx).toBe(3);
      expect(ctrl.isPlaying()).toBe(false);
      expect(timers.pending()).toHaveLength(0);
      expect(visited).toEqual([0, 1, 2, 3]);
      expect(stateChanges).toBeGreaterThanOrEqual(2);
    });

    it('dwells 1500 ms at final record when opt-in Loop is ON, wraps to 0, and stops immediately if Loop is turned OFF mid-dwell', () => {
      const timers = createFakeTimerApi();
      let curIdx = 0;
      const visited: number[] = [];

      const ctrl = createTimelinePlaybackController(
        {
          getBranchSnapshot: () => ({
            recordCount: 3,
            activeIndex: curIdx,
            isTerminal: false,
            isReadOnly: false,
          }),
          seekToIndex(index) {
            curIdx = index;
            visited.push(index);
          },
          executeLiveStep: () => false,
          onStateChange() {},
        },
        { timers: timers.api },
      );

      ctrl.setLoop(true);
      expect(ctrl.isLoopEnabled()).toBe(true);

      ctrl.play();
      expect(timers.pending()[0]!.delayMs).toBe(DIFFUSION_TIMELINE_TICK_MS);

      // Tick 1 -> idx 1
      timers.fireNext();
      expect(curIdx).toBe(1);
      expect(timers.pending()[0]!.delayMs).toBe(DIFFUSION_TIMELINE_TICK_MS);

      // Tick 2 -> idx 2 (final record): enters 1500 ms end dwell!
      timers.fireNext();
      expect(curIdx).toBe(2);
      expect(ctrl.isPlaying()).toBe(true);
      expect(ctrl.getState().dwellingAtEnd).toBe(true);
      expect(timers.pending()).toHaveLength(1);
      expect(timers.pending()[0]!.delayMs).toBe(LOOP_END_DWELL_MS);

      // Dwell completes -> wraps cleanly to 0 and resumes regular tick cadence
      timers.fireNext();
      expect(curIdx).toBe(0);
      expect(ctrl.isPlaying()).toBe(true);
      expect(ctrl.getState().dwellingAtEnd).toBe(false);
      expect(timers.pending()).toHaveLength(1);
      expect(timers.pending()[0]!.delayMs).toBe(DIFFUSION_TIMELINE_TICK_MS);

      // Advance back to idx 2 -> back in 1500 ms dwell
      timers.fireNext(); // 1
      timers.fireNext(); // 2 (dwell)
      expect(timers.pending()[0]!.delayMs).toBe(LOOP_END_DWELL_MS);

      // Disabling Loop mid-dwell cancels dwell immediately (zero dead tick!)
      ctrl.setLoop(false);
      expect(ctrl.isPlaying()).toBe(false);
      expect(timers.pending()).toHaveLength(0);
      expect(visited).toEqual([1, 2, 0, 1, 2]);
    });

    it('streams 1 live AR, DLM, or Spec step per playback tick when starting from fresh Prefill #0', () => {
      const modes = [
        { mode: 'ar' as const, maxNewTokens: 4, expectedSteps: 3 },
        { mode: 'dlm' as const, maxNewTokens: 8, expectedSteps: 2 },
        { mode: 'linear_spec_lora' as const, maxNewTokens: 4, expectedSteps: 1 },
      ];

      for (const spec of modes) {
        const timers = createFakeTimerApi();
        const session = createDiffusionSession(model, {
          config: {
            mode: spec.mode,
            causalContext: true,
            blockLength: 4,
            maxNewTokens: spec.maxNewTokens,
            temperature: 0,
            samplerAThreshold: null,
          },
        });
        session.step(); // Prefill #0 (records.length === 1)
        const getActiveRecs = () => session.getBranchRecords(session.getState().activeBranchId);
        expect(getActiveRecs().length).toBe(1);

        const isTerminal = () => {
          const active = session.getActiveRecord();
          return (
            active === null ||
            active.lifecyclePhase === 'completed_eos' ||
            active.lifecyclePhase === 'completed_max_tokens' ||
            active.lifecyclePhase === 'capacity_exhausted'
          );
        };

        let streamedSteps = 0;
        const ctrl = createTimelinePlaybackController(
          {
            getBranchSnapshot() {
              const recs = getActiveRecs();
              const activeId = session.getState().activeRecordId;
              return {
                recordCount: recs.length,
                activeIndex: Math.max(0, recs.findIndex((r) => r.recordId === activeId)),
                isTerminal: isTerminal(),
                isReadOnly: false,
              };
            },
            seekToIndex(index) {
              const rec = getActiveRecs()[index];
              if (rec) session.seekRecord(rec.recordId);
            },
            executeLiveStep() {
              const before = getActiveRecs().length;
              if (isTerminal()) return false;
              session.step();
              streamedSteps++;
              return getActiveRecs().length > before;
            },
            onStateChange() {},
          },
          { timers: timers.api },
        );

        ctrl.play();
        expect(ctrl.isPlaying()).toBe(true);
        expect(ctrl.getState().mode).toBe('stream');
        // Must NOT synchronously run all steps on click — yields 1 step per timer tick!
        expect(streamedSteps).toBe(0);
        expect(timers.pending()).toHaveLength(1);

        let guard = 0;
        while (ctrl.isPlaying() && guard < 20) {
          const beforeSteps = streamedSteps;
          const fired = timers.fireNext();
          expect(fired).not.toBeNull();
          expect(streamedSteps).toBe(beforeSteps + 1);
          guard++;
        }

        expect(ctrl.isPlaying()).toBe(false);
        expect(timers.pending()).toHaveLength(0);
        expect(streamedSteps).toBeGreaterThanOrEqual(spec.expectedSteps);
        expect(getActiveRecs().length).toBe(1 + streamedSteps);
      }
    });

    it('blocks playback while in read-only Tour mode', () => {
      const timers = createFakeTimerApi();
      const ctrl = createTimelinePlaybackController(
        {
          getBranchSnapshot: () => ({
            recordCount: 5,
            activeIndex: 0,
            isTerminal: false,
            isReadOnly: true,
          }),
          seekToIndex: () => {},
          executeLiveStep: () => true,
          onStateChange: () => {},
        },
        { timers: timers.api },
      );
      ctrl.play();
      expect(ctrl.isPlaying()).toBe(false);
      expect(timers.pending()).toHaveLength(0);
    });
  });

  describe('2. Cutaway 36-Sub-Step Micro-Reveal & SwiGLU Accum Reveal Play', () => {
    it('partitions 36 sub-steps cleanly across 3, 4, and 6 cutaway phases', () => {
      expect(DIFFUSION_MICRO_SUBSTEP_COUNT).toBe(36);
      expect(formatSubStepLabel(0)).toBe('Sub 1/36');
      expect(formatSubStepLabel(35)).toBe('Sub 36/36');

      for (const phaseCount of [3, 4, 6]) {
        const covered = new Set<number>();
        let prevEnd = -1;
        for (let p = 0; p < phaseCount; p++) {
          const range = getPhaseSubStepRange(p, phaseCount);
          expect(range.start).toBe(prevEnd + 1);
          expect(range.end).toBeGreaterThanOrEqual(range.start);
          for (let s = range.start; s <= range.end; s++) {
            expect(mapSubStepToPhase(s, phaseCount)).toBe(p);
            covered.add(s);
          }
          prevEnd = range.end;
        }
        expect(prevEnd).toBe(35);
        expect(covered.size).toBe(36);
      }
    });

    it('loops cutaway stepper sub-steps 0..35 -> 0 while playing and stops cleanly on pause', () => {
      const timers = createFakeTimerApi();
      let curSub = 34;
      const seen: Array<[number, number]> = [];
      let playingFlag = false;

      const stepper = createCutawayStepperPlaybackController(
        {
          getSubStep: () => curSub,
          getPhaseCount: () => 4,
          setSubStep(subStep, phaseIndex) {
            curSub = subStep;
            seen.push([subStep, phaseIndex]);
          },
          onPlayingChange(playing) {
            playingFlag = playing;
          },
        },
        { timers: timers.api },
      );

      stepper.toggle();
      expect(playingFlag).toBe(true);
      expect(timers.pending()[0]!.delayMs).toBe(DIFFUSION_STEPPER_TICK_MS);

      timers.fireNext(); // 35 -> phase 3
      timers.fireNext(); // 0 -> phase 0 (wrapped!)
      timers.fireNext(); // 1 -> phase 0
      expect(seen).toEqual([
        [34, 3],
        [35, 3],
        [0, 0],
        [1, 0],
      ]);

      stepper.pause();
      expect(playingFlag).toBe(false);
      expect(timers.pending()).toHaveLength(0);
    });

    it('rewinds SwiGLU Accum Reveal from 100% -> 0% on Play and smoothly advances 0% -> 100% with wrap', () => {
      expect(resolveSwigluRevealPlayStart(1.0)).toBe(0);
      expect(resolveSwigluRevealPlayStart(0.9995)).toBe(0);
      expect(resolveSwigluRevealPlayStart(0.42)).toBeCloseTo(0.42, 6);

      // Advance smoothly in realistic 100 ms steps across full cycle
      let r = 0;
      const steps = DIFFUSION_SWIGLU_REVEAL_CYCLE_MS / 100;
      for (let i = 0; i < steps; i++) {
        r = advanceSwigluReveal(r, 100);
      }
      expect(r).toBeCloseTo(1.0, 5);
      // Next tick at 1.0 wraps cleanly to 0
      expect(advanceSwigluReveal(1.0, 16)).toBe(0);
    });

    it('applies row-major progressive reveal frontier to active cutaway sheets when activeStepperSubStep is set', () => {
      const session = createDiffusionSession(model, {
        config: { mode: 'ar', blockLength: 4, maxNewTokens: 8, temperature: 0 },
      });
      session.step();
      session.step();
      const ctx = resolveDiffusionSessionContext(session);

      for (const viewMode of ['gqa_rope', 'swiglu', 'embedding', 'output'] as const) {
        const defaultScene = buildDiffusionSpatialScene(ctx, {
          ...DEFAULT_DIFFUSION_FOCUS_STATE,
          viewMode,
          activeStepperStep: 0,
          activeStepperSubStep: null,
          swigluAccumReveal: 1,
        });
        const subScene = buildDiffusionSpatialScene(ctx, {
          ...DEFAULT_DIFFUSION_FOCUS_STATE,
          viewMode,
          activeStepperStep: 0,
          activeStepperSubStep: 2,
          swigluAccumReveal: 1,
        });

        expect(validateSceneGeometryFinite(subScene).valid).toBe(true);
        expect(subScene.sheetRevealData).toBeDefined();
        expect(defaultScene.sheetRevealData).toBeDefined();

        let defaultRevealCount = 0;
        let subRevealCount = 0;
        for (let i = 0; i < (defaultScene.sheetCount ?? 0); i++) {
          if (Math.round(defaultScene.sheetRevealData![i * SHEET_REVEAL_FLOATS]!) === SHEET_REVEAL_ROW_MAJOR) {
            defaultRevealCount++;
          }
        }
        for (let i = 0; i < (subScene.sheetCount ?? 0); i++) {
          const mode = Math.round(subScene.sheetRevealData![i * SHEET_REVEAL_FLOATS]!);
          if (mode === SHEET_REVEAL_ROW_MAJOR) subRevealCount++;
          else expect(mode).toBe(SHEET_REVEAL_NONE);
        }
        expect(defaultRevealCount, `${viewMode} default reveal count`).toBe(0);
        expect(subRevealCount, `${viewMode} sub-step reveal count`).toBeGreaterThan(0);
      }
    });
  });

  describe('3. Axis A — Safe 30–40 Step Scaling (kvCapacity up to 64, < 4 MiB)', () => {
    it('preserves default kvCapacity=32 and maxNewTokens=16 while exposing 64 capacity and [16, 32, 40] presets', () => {
      expect(DIFFUSION_MINI_CONFIG.kvCapacity).toBe(32);
      expect(DEFAULT_DIFFUSION_SESSION_BOUNDS.kvCapacity).toBe(32);
      expect(DIFFUSION_MAX_KV_CAPACITY).toBe(64);
      expect(DIFFUSION_HORIZON_PRESETS).toEqual([16, 32, 40]);

      const defaultSession = createDiffusionSession(model);
      expect(defaultSession.getState().bounds.kvCapacity).toBe(32);
      expect(defaultSession.getState().config.maxNewTokens).toBe(16);

      expect(() =>
        createDiffusionSession(model, { bounds: { kvCapacity: 65 } }),
      ).toThrow(RangeError);
    });

    it('runs 40 AR steps (K=47) with kvCapacity=64 well under 4 MiB with valid KV integrity and finite macro/spec scenes', () => {
      const session = createDiffusionSession(model, {
        bounds: { kvCapacity: 64 },
        config: {
          mode: 'ar',
          causalContext: true,
          blockLength: 4,
          maxNewTokens: 40,
          temperature: 0,
        },
      });
      session.runToCompletion();

      const active = session.getActiveRecord()!;
      expect(active.generatedTokenIds.length).toBe(40);
      expect(active.kvSnapshot.seqLen).toBe(47); // prompt 8 + 39 AR steps committed (40th emitted)
      expect(active.kvSnapshot.capacity).toBe(64);
      expect(verifyKvSnapshotIntegrity(active.kvSnapshot).valid).toBe(true);

      const mem = session.measureMemory();
      expect(mem.withinBudget).toBe(true);
      expect(mem.totalRetainedBytes).toBeLessThan(4 * 1024 * 1024);

      const ctx = resolveDiffusionSessionContext(session);
      const macroScene = buildDiffusionSpatialScene(ctx, {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode: 'macro',
      });
      expect(validateSceneGeometryFinite(macroScene).valid).toBe(true);
      expect(macroScene.kvDepthTicks.some((t) => t.token === 63)).toBe(true);

      const specScene = buildDiffusionSpatialScene(ctx, {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode: 'spec_verify',
      });
      expect(validateSceneGeometryFinite(specScene).valid).toBe(true);
    });

    it('runs 10 DLM blocks (40 tokens, K=48) with kvCapacity=64 well under 4 MiB with valid integrity', () => {
      const session = createDiffusionSession(model, {
        bounds: { kvCapacity: 64 },
        config: {
          mode: 'dlm',
          causalContext: true,
          blockLength: 4,
          maxNewTokens: 40,
          temperature: 0,
          samplerAThreshold: null,
        },
      });
      session.runToCompletion();

      const active = session.getActiveRecord()!;
      expect(active.generatedTokenIds.length).toBe(40);
      expect(active.kvSnapshot.seqLen).toBe(48); // prompt 8 + 10 * 4
      expect(active.kvSnapshot.capacity).toBe(64);
      expect(verifyKvSnapshotIntegrity(active.kvSnapshot).valid).toBe(true);

      const mem = session.measureMemory();
      expect(mem.withinBudget).toBe(true);
      expect(mem.totalRetainedBytes).toBeLessThan(4 * 1024 * 1024);
    });

    it('rebases a capacity_exhausted (32/32) session cleanly when kvCapacity is raised to 64', () => {
      const session = createDiffusionSession(model, {
        bounds: { kvCapacity: 32 },
        config: { mode: 'ar', maxNewTokens: 40, temperature: 0 },
      });
      session.runToCompletion();
      const before = session.getActiveRecord()!;
      expect(before.lifecyclePhase).toBe('capacity_exhausted');
      expect(before.kvSnapshot.seqLen).toBe(32);

      // Raise capacity via updateConfig -> session can step cleanly past 32!
      session.updateConfig({ kvCapacity: 64, maxNewTokens: 40 });
      const next = session.step();
      expect(next.kvSnapshot.capacity).toBe(64);
      expect(next.kvSnapshot.seqLen).toBe(33);
      expect(verifyKvSnapshotIntegrity(next.kvSnapshot).valid).toBe(true);
    });
  });

  describe('4. Tail-Windowed gqaRopeAtlas & Cutaway at K=47 (Keys 15..46 of 47)', () => {
    it('packs tail-aligned [15..46] into 256×256 (<= 512 KiB) with bit-exact values and exact OBB key offsets', () => {
      const session = createDiffusionSession(model, {
        bounds: { kvCapacity: 64 },
        config: { mode: 'ar', maxNewTokens: 40, temperature: 0 },
      });
      session.runToCompletion();

      const ctx = resolveDiffusionSessionContext(session);
      expect(ctx.kvSnapshot.seqLen).toBe(47);
      const trace = ctx.resolveLayerTrace(0);
      expect(trace.attention.kvLen).toBe(47);
      expect(trace.attention.seqLen).toBe(1);

      const ckpt = ctx.record.primaryPassCheckpoint;
      const keyPositionIds = new Int32Array(47);
      for (let i = 0; i < 47; i++) keyPositionIds[i] = i;

      // 1. Direct atlas check
      const atlasRes = buildDiffusionGqaRopeAtlas(
        trace,
        model.layers[0]!,
        model.config,
        {
          layerIndex: 0,
          selectedQHead: 0,
          selectedKvHead: 0,
          positionIds: ckpt.positionIds,
          cachePositions: ckpt.cachePositions,
          keyPositionIds,
          maskMode: ckpt.maskMode,
          loraEnabled: ctx.loraActiveOnDraft,
          snapshotDigest: ctx.kvSnapshot.snapshotDigest,
        },
      );
      expect(atlasRes.atlas.width).toBe(DIFFUSION_GQA_ATLAS_WIDTH);
      expect(atlasRes.atlas.height).toBe(DIFFUSION_GQA_ATLAS_HEIGHT);
      expect(atlasRes.atlas.data.byteLength).toBeLessThanOrEqual(512 * 1024);
      expect(atlasRes.audit.hasOverlap).toBe(false);
      expect(atlasRes.audit.outOfBoundsIds).toHaveLength(0);
      expect(atlasRes.keyTokens).toBe(DIFFUSION_GQA_MAX_KEY);
      expect(atlasRes.totalKeyTokens).toBe(47);
      expect(atlasRes.keyWindowStart).toBe(15);
      expect(atlasRes.keyWindowEnd).toBe(46);
      expect(atlasRes.keyWindowLabel).toBe('Keys 15..46 of 47');
      expect(atlasRes.atlasKey).toMatch(/^[0-9a-f]{16}$/);

      // Bit-exact verification of packed scores_g0, softmax_g0, k_full, v_full against [15..46]
      const scoresRect = atlasRes.scoreSlices[0]!.rect;
      const softmaxRect = atlasRes.softmaxSlices[0]!.rect;
      const kFullRect = atlasRes.slices.k_full!.rect;
      const vFullRect = atlasRes.slices.v_full!.rect;

      const sX0 = Math.round(scoresRect[0] * atlasRes.atlas.width);
      const sY0 = Math.round(scoresRect[1] * atlasRes.atlas.height);
      const pX0 = Math.round(softmaxRect[0] * atlasRes.atlas.width);
      const pY0 = Math.round(softmaxRect[1] * atlasRes.atlas.height);
      const kX0 = Math.round(kFullRect[0] * atlasRes.atlas.width);
      const kY0 = Math.round(kFullRect[1] * atlasRes.atlas.height);
      const vX0 = Math.round(vFullRect[0] * atlasRes.atlas.width);
      const vY0 = Math.round(vFullRect[1] * atlasRes.atlas.height);

      expect(Math.round(scoresRect[2] * atlasRes.atlas.width)).toBe(32);
      expect(Math.round(kFullRect[3] * atlasRes.atlas.height)).toBe(32);

      for (let localK = 0; localK < 32; localK++) {
        const absK = 15 + localK;
        const [sVal, sMask] = readAtlasTexel(atlasRes.atlas.data, atlasRes.atlas.width, sX0 + localK, sY0);
        const [pVal, pMask] = readAtlasTexel(atlasRes.atlas.data, atlasRes.atlas.width, pX0 + localK, pY0);
        expect(sVal).toBe(trace.attention.scores[absK]!);
        expect(sMask).toBe(0);
        expect(pVal).toBe(trace.attention.probs[absK]!);
        expect(pMask).toBe(0);

        // Verify k_full & v_full row = localK maps to absK (kvProjOutDim = 64)
        const [kVal] = readAtlasTexel(atlasRes.atlas.data, atlasRes.atlas.width, kX0, kY0 + localK);
        const [vVal] = readAtlasTexel(atlasRes.atlas.data, atlasRes.atlas.width, vX0, vY0 + localK);
        expect(kVal).toBe(trace.attention.kFull[absK * model.config.kvProjOutDim]!);
        expect(vVal).toBe(trace.attention.vFull[absK * model.config.kvProjOutDim]!);
      }

      // 2. Full GQA cutaway scene + OBB picking coordinate decoding at local col 0 (-> k=15) and 31 (-> k=46)
      const gqaFocus: DiffusionFocusState = {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode: 'gqa_rope',
        selectedLayerIndex: 0,
        selectedQHead: 0,
        selectedKvHead: 0,
      };
      const baseScene = buildDiffusionSpatialScene(ctx, gqaFocus);
      expect(validateSceneGeometryFinite(baseScene).valid).toBe(true);
      expect(baseScene.subtitle).toContain('Keys 15..46 of 47');
      expect(baseScene.provenanceBadges.some((b) => b.label === 'Keys 15..46 of 47')).toBe(true);
      expect(baseScene.diagnostics?.keyWindowStart).toBe(15);
      expect(baseScene.diagnostics?.keyWindowEnd).toBe(46);
      expect(baseScene.diagnostics?.totalKeyTokens).toBe(47);

      const scorePickBox = baseScene.solidPickBoxes.find((b) => b.partId === 'scores_g0')!;
      expect(scorePickBox).toBeDefined();
      expect(scorePickBox.gridCols).toBe(32);

      // Pick local col 0 -> must decode to absolute key k=15!
      const hitStart = pickMacroBay(
        makeDirectRayAtBoxCell(scorePickBox, 0, 0),
        [scorePickBox],
        [],
      );
      const idStart = pickHitToDiffusionCell(hitStart, 'gqa_rope');
      expect(idStart).not.toBeNull();
      const scenePinStart = buildDiffusionSpatialScene(ctx, { ...gqaFocus, pinnedCell: idStart });
      expect(scenePinStart.activeFormula?.coordLabel).toContain('k=15');
      expect(scenePinStart.activeFormula?.headBadge).toContain('Keys 15..46 of 47');
      expect(scenePinStart.cellPopover?.badge).toContain('Keys 15..46 of 47');

      // Pick local col 31 -> must decode to absolute key k=46!
      const hitEnd = pickMacroBay(
        makeDirectRayAtBoxCell(scorePickBox, 0, 31),
        [scorePickBox],
        [],
      );
      const idEnd = pickHitToDiffusionCell(hitEnd, 'gqa_rope');
      expect(idEnd).not.toBeNull();
      const scenePinEnd = buildDiffusionSpatialScene(ctx, { ...gqaFocus, pinnedCell: idEnd });
      expect(scenePinEnd.activeFormula?.coordLabel).toContain('k=46');
      expect(Number(scenePinEnd.activeFormula?.valueText)).toBeCloseTo(trace.attention.scores[46]!, 4);

      // Pick k_full local row 0 -> absolute token 15, local row 31 -> absolute token 46!
      const kPickBox = baseScene.solidPickBoxes.find((b) => b.partId === 'k_full')!;
      expect(kPickBox).toBeDefined();
      expect(kPickBox.absoluteTokenOffset).toBe(15);
      const hitK0 = pickMacroBay(makeDirectRayAtBoxCell(kPickBox, 0, 0), [kPickBox], []);
      const hitK31 = pickMacroBay(makeDirectRayAtBoxCell(kPickBox, 31, 0), [kPickBox], []);
      const idK0 = pickHitToDiffusionCell(hitK0, 'gqa_rope');
      const idK31 = pickHitToDiffusionCell(hitK31, 'gqa_rope');
      expect(idK0?.absPosition).toBe(15);
      expect(idK31?.absPosition).toBe(46);
      const scenePinK0 = buildDiffusionSpatialScene(ctx, { ...gqaFocus, pinnedCell: idK0 });
      const scenePinK31 = buildDiffusionSpatialScene(ctx, { ...gqaFocus, pinnedCell: idK31 });
      expect(scenePinK0.activeFormula?.coordLabel).toBe('[15,0] · p=15');
      expect(scenePinK31.activeFormula?.coordLabel).toBe('[46,0] · p=46');
      expect(scenePinK31.activeFormula?.headBadge).toContain('Keys 15..46 of 47');
    });

    it('keeps keyWindowStart=0 and keyWindowLabel=null when K <= 32', () => {
      const session = createDiffusionSession(model, {
        config: { mode: 'ar', maxNewTokens: 8, temperature: 0 },
      });
      session.step();
      session.step();
      const ctx = resolveDiffusionSessionContext(session);
      const trace = ctx.resolveLayerTrace(0);
      const ckpt = ctx.record.primaryPassCheckpoint;
      const keyPositionIds = new Int32Array(trace.attention.kvLen);
      for (let i = 0; i < keyPositionIds.length; i++) keyPositionIds[i] = i;

      const atlasRes = buildDiffusionGqaRopeAtlas(
        trace,
        model.layers[0]!,
        model.config,
        {
          layerIndex: 0,
          selectedQHead: 0,
          selectedKvHead: 0,
          positionIds: ckpt.positionIds,
          cachePositions: ckpt.cachePositions,
          keyPositionIds,
          maskMode: ckpt.maskMode,
          loraEnabled: ctx.loraActiveOnDraft,
          snapshotDigest: ctx.kvSnapshot.snapshotDigest,
        },
      );
      expect(atlasRes.keyWindowStart).toBe(0);
      expect(atlasRes.keyWindowEnd).toBe(8);
      expect(atlasRes.totalKeyTokens).toBe(9);
      expect(atlasRes.keyWindowLabel).toBeNull();
    });
  });

  describe('5. URL Deep-Linking (?view=&step=), Live DPR Listener & DOM Wiring Contracts', () => {
    it('parses ?view=&step= safely across all 7 views, mask_explorer steps, and malformed inputs', () => {
      expect(parseDiffusionViewQuery('?view=gqa_rope&step=2')).toEqual({
        viewMode: 'gqa_rope',
        stepperStep: 2,
        maskTab: null,
      });

      // Clamps out-of-range step for gqa_rope (6 phases -> max 5)
      expect(parseDiffusionViewQuery('?view=gqa_rope&step=99')).toEqual({
        viewMode: 'gqa_rope',
        stepperStep: 5,
        maskTab: null,
      });

      // mask_explorer maps step 0..4 to mask tabs
      expect(parseDiffusionViewQuery('?view=mask_explorer&step=3')).toEqual({
        viewMode: 'mask_explorer',
        stepperStep: 3,
        maskTab: 'causal_commit_verify',
      });

      // Unknown view and negative/non-numeric step are rejected cleanly
      expect(parseDiffusionViewQuery('?view=not_a_view&step=-5')).toEqual({
        viewMode: null,
        stepperStep: null,
        maskTab: null,
      });
    });

    it('syncs ?view=&step= via window.history.replaceState while preserving unrelated query params and hash', () => {
      const prevWindow = (globalThis as Record<string, unknown>).window;
      const replaceState = vi.fn((_state: unknown, _title: string, url?: string | URL | null) => {
        if (typeof url === 'string') {
          const parsed = new URL(url, 'http://localhost');
          mockWin.location.search = parsed.search;
          mockWin.location.hash = parsed.hash;
        }
      });
      const mockWin = {
        location: {
          pathname: '/diffusion/',
          search: '?foo=bar',
          hash: '#top',
        },
        history: {
          state: null,
          replaceState,
        },
      };
      (globalThis as Record<string, unknown>).window = mockWin;
      try {
        syncDiffusionViewQuery('swiglu', 3, 'joint_training');
        expect(replaceState).toHaveBeenCalledTimes(1);
        expect(mockWin.location.search).toBe('?foo=bar&view=swiglu&step=3');
        expect(mockWin.location.hash).toBe('#top');

        syncDiffusionViewQuery('macro', 0, 'joint_training');
        expect(mockWin.location.search).toBe('?foo=bar&view=macro');

        syncDiffusionViewQuery('mask_explorer', 0, 'block_bidir');
        expect(mockWin.location.search).toBe('?foo=bar&view=mask_explorer&step=2');
      } finally {
        if (prevWindow === undefined) {
          delete (globalThis as Record<string, unknown>).window;
        } else {
          (globalThis as Record<string, unknown>).window = prevWindow;
        }
      }
    });

    it('re-subscribes watchDevicePixelRatio on DPR transitions and disposes cleanly', () => {
      const prevWindow = (globalThis as Record<string, unknown>).window;
      const listeners = new Map<string, Set<() => void>>();
      const mockWin = {
        devicePixelRatio: 1,
        matchMedia(query: string) {
          let set = listeners.get(query);
          if (!set) {
            set = new Set();
            listeners.set(query, set);
          }
          return {
            media: query,
            matches: true,
            addEventListener(_ev: string, fn: () => void) {
              set!.add(fn);
            },
            removeEventListener(_ev: string, fn: () => void) {
              set!.delete(fn);
            },
          };
        },
      };
      (globalThis as Record<string, unknown>).window = mockWin;
      try {
        let fires = 0;
        const dispose = watchDevicePixelRatio(() => {
          fires++;
        });
        expect(listeners.get('(resolution: 1dppx)')?.size).toBe(1);

        // Simulate monitor move from 1x -> 2x
        mockWin.devicePixelRatio = 2;
        for (const fn of [...(listeners.get('(resolution: 1dppx)') ?? [])]) fn();
        expect(fires).toBe(1);
        expect(listeners.get('(resolution: 1dppx)')?.size).toBe(0);
        expect(listeners.get('(resolution: 2dppx)')?.size).toBe(1);

        // Teardown removes listener cleanly and ignores subsequent events
        dispose();
        expect(listeners.get('(resolution: 2dppx)')?.size).toBe(0);
      } finally {
        if (prevWindow === undefined) {
          delete (globalThis as Record<string, unknown>).window;
        } else {
          (globalThis as Record<string, unknown>).window = prevWindow;
        }
      }
    });

    it('wires watchDevicePixelRatio teardown, URL deep-linking, and timeline scrollIntoView in app sources', () => {
      const appSrc = fs.readFileSync(
        path.resolve(__dirname, '../src/diffusion/app/spatialApp.ts'),
        'utf8',
      );
      const dockSrc = fs.readFileSync(
        path.resolve(__dirname, '../src/diffusion/app/timelineDock.ts'),
        'utf8',
      );
      expect(appSrc).toContain('watchDevicePixelRatio');
      expect(appSrc).toContain('unwatchDpr()');
      expect(appSrc).toContain('parseDiffusionViewQuery');
      expect(appSrc).toContain('syncDiffusionViewQuery');
      expect(dockSrc).toContain("scrollIntoView({ block: 'nearest', inline: 'nearest' })");
      expect(dockSrc).toContain("scrubSlider.type = 'range'");
    });
  });
});
