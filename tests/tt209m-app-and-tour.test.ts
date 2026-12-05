import { describe, expect, it } from 'vitest';
import {
  buildRepairViewHtml,
  buildSamplersViewHtml,
  collectCharts2DTextAudit,
} from '../src/tt209m/app/charts2d';
import {
  buildTt209mSwitcherEntries,
  createTt209mAtlasTracker,
  createTt209mIdleRafScheduler,
} from '../src/tt209m/app/spatialApp';
import { MODEL_REGISTRY } from '../src/shared/modelRegistry';
import { loadTt209mTraces } from '../src/tt209m/dataLoader';
import { createTt209mSession } from '../src/tt209m/session';
import {
  createTt209mGuidedTour,
  TT209M_TOUR_ACTS,
  TT209M_TOUR_BEATS,
} from '../src/tt209m/story/guidedTour';
import { ALL_ARM_IDS, findForbiddenTt209mString } from '../src/tt209m/types';

describe('TT209M App Helpers, Native-2D Charts Hygiene & 16-Beat Guided Tour', () => {
  it('IDLE-RAF scheduler settles to inactive after one-shot frame and cancels cleanly', () => {
    let queuedCb: (() => void) | null = null;
    let frames = 0;
    const sched = createTt209mIdleRafScheduler({
      onFrame: () => {
        frames += 1;
      },
      requestFrameFn: (cb) => {
        queuedCb = cb;
        return 1;
      },
      cancelFrameFn: () => {
        queuedCb = null;
      },
    });

    expect(sched.isActive()).toBe(false);
    sched.requestOneShot();
    expect(sched.isActive()).toBe(true);
    expect(queuedCb).not.toBeNull();

    queuedCb!();
    expect(frames).toBe(1);
    expect(sched.isActive()).toBe(false);

    sched.requestOneShot();
    sched.stop();
    expect(sched.isActive()).toBe(false);
    expect(queuedCb).toBeNull();
  });

  it('atlas upload tracker deduplicates unchanged atlas keys across orbit drags', () => {
    const tracker = createTt209mAtlasTracker();
    expect(tracker.shouldUpload('macro:arm3:0')).toBe(true);
    tracker.recordUpload('macro:arm3:0', 131072);
    expect(tracker.shouldUpload('macro:arm3:0')).toBe(false);
    expect(tracker.getUploadCount()).toBe(1);
    expect(tracker.getByteLength()).toBe(131072);

    tracker.clear();
    expect(tracker.getByteLength()).toBe(0);
    expect(tracker.getAtlasKey()).toBeNull();
  });

  it('buildTt209mSwitcherEntries returns MODEL_REGISTRY directly without duplication or mutation', () => {
    const entries = buildTt209mSwitcherEntries();
    expect(entries).toBe(MODEL_REGISTRY);
    expect(entries.filter((e) => e.id === 'tt209m')).toHaveLength(1);
  });

  it('collectCharts2DTextAudit has zero forbidden strings and renders EXPLORATORY, CANARY, and 0 B diff', async () => {
    const traces = await loadTt209mTraces();
    const session = createTt209mSession();
    const spec = session.getSpec();

    for (const armId of ALL_ARM_IDS) {
      session.patchState({ activeArmId: armId });
      const texts = collectCharts2DTextAudit(spec, session.getState(), traces);
      expect(texts).toHaveLength(3);
      for (const txt of texts) {
        expect(findForbiddenTt209mString(txt)).toBeNull();
      }
      if (armId === 'arm1_rope') {
        expect(texts[1]).toContain('PASS min H=');
      } else {
        expect(texts[1]).toContain('CANARY');
      }
      expect(texts[2]).toContain('EXPLORATORY');
      expect(texts[2]).toContain('0 B');
    }
  });

  it('16-beat guided tour covers all 4 acts & restores Free-Explore state byte-for-byte on exit', () => {
    expect(TT209M_TOUR_ACTS).toHaveLength(4);
    expect(TT209M_TOUR_BEATS).toHaveLength(16);

    for (const beat of TT209M_TOUR_BEATS) {
      expect(findForbiddenTt209mString(beat.title)).toBeNull();
      expect(findForbiddenTt209mString(beat.narration)).toBeNull();
    }

    const session = createTt209mSession({
      viewId: 'bridge_dct',
      activeArmId: 'case_b',
      selectedLayer: 7,
    });
    const tour = createTt209mGuidedTour();
    const snap = {
      sessionState: { ...session.getState() },
      drawerOpen: true,
      drawerTab: 'ledger' as const,
      cameraPose: {
        target: [1, 2, 3] as const,
        azimuthDeg: 45,
        elevationDeg: 30,
        distance: 15,
        fovDeg: 34,
      },
    };

    const started = tour.start(snap);
    expect(started.active).toBe(true);
    expect(started.currentIndex).toBe(0);

    const next = tour.next();
    expect(next.currentIndex).toBe(1);
    const jumped = tour.goTo(15);
    expect(jumped.currentIndex).toBe(15);
    expect(jumped.currentBeat.openDrawerTab).toBe('sim');

    const restored = tour.exit();
    expect(tour.getState().active).toBe(false);
    expect(restored).toEqual(snap);
  });

  it('verifies Tour factual fidelity [H4] and View 5/6/7 truthfulness [M2][M7][M10]', async () => {
    const traces = await loadTt209mTraces();
    const session = createTt209mSession();
    const spec = session.getSpec();

    // [H4] Tour Beats 6, 9, 10, 11, 12, 13, 14 factual numbers
    expect(TT209M_TOUR_BEATS[5]!.narration).toContain('204.8/256');
    expect(TT209M_TOUR_BEATS[5]!.narration).toContain('228.2/256');
    expect(TT209M_TOUR_BEATS[8]!.narration).toContain('+17.00 pp on Arm 1');
    expect(TT209M_TOUR_BEATS[9]!.statePatch.e3aItemIdx).toBe(0);
    expect(TT209M_TOUR_BEATS[10]!.narration).toContain('-96.0 pp');
    expect(TT209M_TOUR_BEATS[10]!.narration).toContain('-3.0 pp');
    expect(TT209M_TOUR_BEATS[11]!.statePatch.mbePolicy).toBe('tiled');
    expect(TT209M_TOUR_BEATS[12]!.narration).toContain('Static T=16');
    expect(TT209M_TOUR_BEATS[13]!.narration).toContain('45,776 cumulative');
    expect(TT209M_TOUR_BEATS[13]!.narration).toContain('3.980 to 3.793');
    expect(TT209M_TOUR_BEATS[13]!.narration).toContain('35.0%');
    expect(TT209M_TOUR_BEATS[13]!.narration).toContain('28.0%');

    // [M7] View 5 Item #100 does not silently display Item #0 T=16 unmasking
    session.patchState({ activeArmId: 'arm3_dilution', e3aItemIdx: 1 });
    const [repairTxt, samplersTxt, scoreTxt] = collectCharts2DTextAudit(
      spec,
      session.getState(),
      traces,
    );
    expect(repairTxt).toContain('Item #100');
    expect(repairTxt).toContain('single-pass logits only');

    // [M10] View 6 shows explicit 74-doc vs 1-doc scope tags
    expect(samplersTxt).toContain('74-doc Stage D Corpus');
    expect(samplersTxt).toContain('1-doc 256-tok Replay');

    // [M7] View 7 shows Case B both tiled and zero_right MBE
    expect(scoreTxt).toContain('-3.0 pp');
    expect(scoreTxt).toContain('+18.0 pp');

    // [M11] Trace-load failure propagates visible warning on Native-2D Views 5 & 6 with zero synthetic fallback
    const repairErr = buildRepairViewHtml(spec, session.getState(), null, 'HTTP 503 offline').auditText;
    const samplersErr = buildSamplersViewHtml(
      spec,
      session.getState(),
      null,
      null,
      'HTTP 503 offline',
    ).auditText;
    expect(repairErr).toContain('HTTP 503 offline');
    expect(repairErr).toContain('No synthetic fallback plotted');
    expect(samplersErr).toContain('HTTP 503 offline');
    expect(samplersErr).toContain('No synthetic fallback plotted');
  });
});
