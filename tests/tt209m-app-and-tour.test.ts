import { describe, expect, it } from 'vitest';
import {
  buildRepairViewHtml,
  buildSamplersViewHtml,
  buildScoreboardViewHtml,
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
    expect(repairTxt).toContain('single-pass predictions');

    // [M10] View 6 shows explicit aggregate vs replay scope tags
    expect(samplersTxt).toContain('Stage D E4 aggregate');
    expect(samplersTxt).toContain('1-document, 256-token replay');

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

it('joins all sampled tokens to their own pre-update ranks, preserves 30 log probabilities', async () => {
  const t = await loadTt209mTraces();
  const s = createTt209mSession({ showBonusArms: true });
  let joins = 0, differs = 0, outside = 0, labels = 0;
  for (const activeArmId of ALL_ARM_IDS) {
    const html = (e3aItemIdx: 0 | 1, e3aStep = 0) => buildRepairViewHtml(s.getSpec(),
      { ...s.getState(), activeArmId, e3aItemIdx, e3aStep }, t).html;
    const [iter, single] = t.diffusionRepairTrace.e3a.items;
    for (const pred of single.byArm[activeArmId].top5Predictions) {
      expect(Number.isFinite(pred.logProb)).toBe(true);
      expect(html(1)).toContain(`Probability · ${pred.prob}\nLog probability · ${pred.logProb}`);
      labels++;
    }
    for (const step of iter.byArm[activeArmId].iterativeUnmasking!.steps) {
      const slot = step.unmaskedSlots[0], tid = step.slotTokenIds[slot], top = step.pickedTop3TokenIds;
      expect(html(0, step.stepIndex)).toContain(
        `Sampled #${tid} · top-1 before update #${top[0]} · p ${step.pickedTop3Probs[0]}`);
      joins++;
      if (tid !== top[0]) differs++;
      if (!top.includes(tid)) outside++;
    }
  }
  expect({ labels, joins, differs, outside }).toEqual({ labels: 30, joins: 96, differs: 53, outside: 38 });
});

it('keeps the TT3 comparison set and derives measurement corrections without editing evidence', async () => {
  const { ledgerCopy } = await import('../src/tt209m/app/researchDrawer');
  const spec = createTt209mSession().getSpec();
  const entries = spec.findingsLedger.entries;
  const card = (id: string) => ledgerCopy(spec, entries.find(e => e.id === id)!);
  for (const e of entries) expect(card(e.id).headline).toContain(e.evidenceAxes.scope);
  expect(card('TT3').headline).toContain('4 flagship arms');
  const { arm2_nope_option2c: bonus, arm1_rope: rope } = spec.stageDScoreboard.arms;
  expect([bonus, rope].map(r => r.phase3.e3a_reversal.tower_b_acc)).toEqual([0.5825, 0.555]);
  expect([bonus, rope].map(r => r.phase25.decoders.edlm_k8.olmo_cross_family_genppl)).toEqual([16.719, 17.859]);
  expect(card('TT10').text).toMatch(/39.984–64.935.*16.719–24.859.*1.3101.*3.1865.*3.6599/);
  expect(card('TT11').text).toContain('exploratory 3B WSD');
  expect(card('TT15').text).toContain('0.001612');
  expect(TT209M_TOUR_BEATS[14].narration).toContain('75,478');
});

it('never attributes missing replay to Stage D, nor Stage D to replay', async () => {
  const t = await loadTt209mTraces();
  const s = createTt209mSession();
  const spec = s.getSpec();
  const warning = 'http://offline/' + 'x'.repeat(400);
  let alarms = 0;
  for (const activeArmId of ALL_ARM_IDS) {
    const state = { ...s.getState(), activeArmId };
    const repair = buildRepairViewHtml(spec, state, null, warning).html;
    expect(repair).not.toMatch(/Item #0|T4 REPLAY|T4 SINGLE|<text[^>]*>[^<]*offline/);
    for (const [bundle, error] of [[null, null], [null, warning], [t, null]] as const) {
      const cards = buildSamplersViewHtml(spec, state, bundle, null, error).html;
      expect(cards).not.toMatch(/74-doc|<text[^>]*>[^<]*offline/i);
      for (const sk of ['static_t16', 's2d2_reject_only', 'edlm_k8'] as const) {
        const card = cards.split(`data-testid="tt209m-sampler-card-${sk}"`)[1].split('tt209m-sampler-kpi')[0];
        const failed = spec.stageDScoreboard.arms[activeArmId].phase25.decoders[sk].chunk_256_entropy_min_bits < 4;
        if (failed && bundle) alarms++;
        expect(card).toContain(failed ? 'Aggregate CANARY' : 'Aggregate PASS');
        expect(card).toContain(bundle ? 'Replay PASS' : error ? 'Replay unavailable' : 'Replay pending');
        if (!bundle) expect(card).not.toMatch(/(?:ESS|Accept): <b>\d|Replay (PASS|CANARY)/);
      }
    }
  }
  expect(alarms).toBe(11);
});

it('treats measured zero, the exact threshold and absent sources independently', async () => {
  const { entropyStatus } = await import('../src/tt209m/app/charts2d');
  expect([0, 3.99, 4, 5, undefined, NaN].map(entropyStatus))
    .toEqual(['CANARY', 'CANARY', 'PASS', 'PASS', null, null]);
});

it('shows only matching saved mini arm + decoder as Live, without resampling', () => {
  const s = createTt209mSession();
  const text = () => buildSamplersViewHtml(s.getSpec(), s.getState(), null, s.getActiveBranch().samplerRun).auditText;
  expect(text()).toContain('T3 LIVE');
  s.patchState({ samplerKind: 'static_t16' });
  expect(text()).toContain('T3 MINI READY');
  s.patchState({ samplerKind: 's2d2_reject_only' });
  expect(text()).toContain('T3 MINI READY');
  s.forkMiniBranch();
  s.runMiniSampler();
  expect(text()).toContain('T3 LIVE');
  s.runMiniSampler('s2d2_reject_only', 'case_b');
  expect(text()).toContain('T3 MINI READY');
  s.switchMiniBranch('b0');
  s.patchState({ samplerKind: 'edlm_k8' });
  expect(text()).toContain('T3 LIVE');
  expect(s.getActiveBranch().stepCount).toBe(0);
});

it('restores the whole experiment, drawer locals and sequence across nested changes', () => {
  const s = createTt209mSession({ activeArmId: 'case_b' });
  s.forkMiniBranch();
  s.forkMiniBranch();
  s.runMiniSampler('static_t16');
  const original = s.snapshot();
  const tour = createTt209mGuidedTour();
  const start = { sessionState: s.getState(), workspace: s.snapshot(),
    drawerOpen: true, drawerTab: 'ledger' as const, cameraPose: null,
    drawerState: { ledgerFilter: 'core_hypothesis', miniArm: 'case_b' as const } };
  tour.start(start);
  expect(tour.getState().retainedLogitBytes).toBe(3 * 960);
  tour.goTo(3);
  expect(tour.goTo(NaN).currentIndex).toBe(3);
  expect(tour.start({ ...start, drawerOpen: false }).currentIndex).toBe(3);
  start.workspace.branches[0].lastLogitsSnapshot.fill(1);
  s.runMiniForward('arm1_rope');
  s.forkMiniBranch();
  s.forkMiniBranch();
  const restored = tour.exit()!;
  expect(tour.getState().retainedLogitBytes).toBe(0);
  expect(restored.drawerState).toEqual(start.drawerState);
  expect(restored.drawerOpen).toBe(true);
  s.restore(restored.workspace!);
  expect(s.snapshot()).toEqual(original);
  expect(() => s.restore({ ...original, state: { ...original.state, activeBranchId: 'b9' } })).toThrow();
  expect(s.snapshot()).toEqual(original);
  expect(s.forkMiniBranch().id).toBe('b3');
});

it('reserves an entropy legend band and names plotted WSD and selected ESS values', async () => {
  const t = await loadTt209mTraces();
  const s = createTt209mSession();
  const [repair, sampler, score] = collectCharts2DTextAudit(s.getSpec(), s.getState(), t);
  expect(repair).toContain('Min H');
  expect(sampler).toContain('ESS=' + t.samplerTrace.byArm.arm3_dilution.samplers.edlm_k8.blockSummaries[0].ess);
  expect(score).toContain('Spliced NLL (nats)');
  expect(score).toContain('Training tokens');
  expect(buildRepairViewHtml(s.getSpec(), s.getState(), t).html).toMatch(/Mean H[\s\S]*?y="32"[^>]*fill="transparent"/);
});

it('keeps a missing individual decoder distinct from a failed chunk or a measured zero', async () => {
  const s = createTt209mSession();
  const partial = structuredClone(await loadTt209mTraces());
  const samplers = partial.samplerTrace.byArm.arm3_dilution.samplers;
  Reflect.deleteProperty(samplers, 'edlm_k8');
  const cards = buildSamplersViewHtml(s.getSpec(), s.getState(), partial).html;
  expect(cards).toContain('Replay missing');
  expect(cards).toContain('Missing replay');
  expect(cards.match(/Replay PASS/g)).toHaveLength(2);
  expect(cards).not.toMatch(/\+ T4 replay|Replay unavailable/);
});


it('plots training loss curves at actual denoiser token counts without inferring early MBE samples (#24)', () => {
  const s = createTt209mSession({ showBonusArms: true });
  const spec = s.getSpec();
  const { html } = buildScoreboardViewHtml(spec, s.getState());
  const svg = html.match(/<svg[^>]*data-testid="tt209m-training-curves-svg"[\s\S]*?<\/svg>/)?.[0] ?? '';
  expect(svg).toContain('0M');
  expect(svg).toContain('250M');
  expect(svg).toContain('500M');
  expect(svg).toContain('650M');
  const parsePolylineX = (armId: string): number[] => {
    const m = svg.match(new RegExp('<polyline[^>]*data-arm-id="' + armId + '"[^>]*points="([^"]+)"'));
    expect(m, 'missing polyline for ' + armId).toBeTruthy();
    return m![1]!.trim().split(/\s+/).map(pt => Number(pt.split(',')[0]));
  };
  const caseBX = parsePolylineX('case_b');
  const dilX = parsePolylineX('arm3_dilution');
  const mbeX = parsePolylineX('arm3_b32_mbe');
  expect(caseBX).toHaveLength(64);
  expect(dilX).toHaveLength(64);
  expect(mbeX).toHaveLength(64);
  const tickX = (label: string): number => {
    const m = svg.match(new RegExp('<text[^>]*x="([0-9.]+)"[^>]*>' + label + '<\/text>'));
    expect(m, 'missing tick ' + label).toBeTruthy();
    return Number(m![1]);
  };
  const x0 = tickX('0M');
  const x500 = tickX('500M');
  const x650 = tickX('650M');
  const expectedX = (tokM: number) => x0 + (tokM / 500) * (x500 - x0);
  // Case B stops at 475M, strictly before 500M
  expect(caseBX[0]).toBeCloseTo(expectedX(0.07), 0);
  expect(caseBX.at(-1)!).toBeCloseTo(expectedX(475), 0);
  expect(caseBX.at(-1)!).toBeLessThan(x500 - 10);
  // Base Dilution ends near 500M (499.97M)
  expect(dilX[0]).toBeCloseTo(expectedX(0.07), 0);
  expect(dilX.at(-1)!).toBeCloseTo(expectedX(499.97), 0);
  // B=32 MBE continuation starts just beyond 500M (500.07M) and ends just beyond 650M (650.01M)
  expect(mbeX[0]!).toBeGreaterThanOrEqual(x500);
  expect(mbeX[0]!).toBeCloseTo(expectedX(500.07), 0);
  expect(mbeX.at(-1)!).toBeGreaterThanOrEqual(x650);
  expect(mbeX.at(-1)!).toBeCloseTo(expectedX(650.01), 0);
  // Early hover bands (< 500M) must not infer B=32 MBE samples; post-475M bands must not invent Case B
  const bands = Array.from(svg.matchAll(/<rect[^>]*data-metric[^>]*aria-label="([^"]+)"/g), m => m[1]!);
  expect(bands).toHaveLength(64);
  expect(bands[0]).toContain('13.851');
  expect(bands[0]).not.toContain('B=32 MBE');
  expect(bands[0]).not.toContain('7.016');
  const mbeStartBand = bands.find(b => b.includes('500.07M'));
  expect(mbeStartBand).toBeTruthy();
  expect(mbeStartBand).toContain('7.016');
  expect(mbeStartBand).not.toContain('Case B');
  // Core-only mode rescales cleanly to 0M..500M with Case B still ending at 475M
  const coreSvg = buildScoreboardViewHtml(spec, { ...s.getState(), showBonusArms: false }).html
    .match(/<svg[^>]*data-testid="tt209m-training-curves-svg"[\s\S]*?<\/svg>/)?.[0] ?? '';
  expect(coreSvg).toContain('500M');
  expect(coreSvg).not.toContain('650M');
  const coreCaseBEnd = Number(coreSvg.match(/<polyline[^>]*data-arm-id="case_b"[^>]*points="([^"]+)"/)![1]!.trim().split(/\s+/).at(-1)!.split(',')[0]);
  const coreDilEnd = Number(coreSvg.match(/<polyline[^>]*data-arm-id="arm3_dilution"[^>]*points="([^"]+)"/)![1]!.trim().split(/\s+/).at(-1)!.split(',')[0]);
  expect(coreCaseBEnd).toBeLessThan(coreDilEnd - 10);
});

it('discloses EDLM batch-equivalent NFE alongside actual serial Tower A calls (#41)', () => {
  const s = createTt209mSession({ activeArmId: 'arm1_rope', samplerKind: 'edlm_k8' });
  const run = s.runMiniSampler('edlm_k8', 'arm1_rope');
  expect(run.nfe).toBe(33);
  expect(run.denoiseCalls).toBe(32);
  expect(run.towerACalls).toBe(8);
  const txt = buildSamplersViewHtml(s.getSpec(), s.getState(), null, run).auditText;
  expect(txt).toContain('NFE=33 batch-equivalent');
  expect(txt).toContain('8 serial Tower A calls');
});

it('distinguishes Replay pending vs Replay unavailable vs Missing replay in View 5 top KPIs (P3-1)', async () => {
  const traces = await loadTt209mTraces();
  const s = createTt209mSession({ activeArmId: 'arm3_dilution', e3aItemIdx: 0 });
  const spec = s.getSpec();
  const state = s.getState();

  const extractTopKpis = (html: string): string => {
    const m = html.match(/Active Arm Bidir Margin[\s\S]*?Stage D Reversal Acc/);
    expect(m).toBeTruthy();
    return m![0]!;
  };

  // Pending: traces === null, no error
  const pendingHtml = buildRepairViewHtml(spec, state, null, null).html;
  const pendingKpis = extractTopKpis(pendingHtml);
  expect(pendingKpis).toContain('Replay pending');
  expect(pendingKpis).not.toContain('Replay unavailable');
  expect(pendingKpis).not.toContain('Not measured here');

  // Failed: traces === null, tracesError != null
  const errorHtml = buildRepairViewHtml(spec, state, null, 'HTTP 503 offline').html;
  const errorKpis = extractTopKpis(errorHtml);
  expect(errorKpis).toContain('Replay unavailable');
  expect(errorKpis).not.toContain('Replay pending');
  expect(errorKpis).not.toContain('Not measured here');

  // Missing arm entry when traces loaded
  const partial = structuredClone(traces);
  Reflect.deleteProperty(partial.diffusionRepairTrace.e3a.items[0]!.byArm, 'arm3_dilution');
  const missingHtml = buildRepairViewHtml(spec, state, partial, null).html;
  const missingKpis = extractTopKpis(missingHtml);
  expect(missingKpis).toContain('Missing replay');
  expect(missingKpis).not.toContain('Not measured here');

  // Loaded: renders measured margins in nats
  const loadedHtml = buildRepairViewHtml(spec, state, traces, null).html;
  const loadedKpis = extractTopKpis(loadedHtml);
  expect(loadedKpis).toContain('nats');
  expect(loadedKpis).not.toContain('Replay pending');
  expect(loadedKpis).not.toContain('Replay unavailable');
});
