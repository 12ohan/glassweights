import { expect, test, type Locator, type Page } from '@playwright/test';
import type { DiffusionSpatialDebugHandle } from '../../src/diffusion/app/spatialApp';
import type { DorySpatialDebugHandle, DorySpatialDebugSnapshot } from '../../src/dory/app/types';
import type { SigmaSpatialDebugHandle, SigmaSpatialDebugSnapshot } from '../../src/sigma/app/types';
import type { Tt209mSpatialDebugHandle, Tt209mSpatialDebugSnapshot } from '../../src/tt209m/app/types';
import type { TwoTowerTelemetrySnapshot } from '../../src/twotower/app/spatialApp';
import type { UniSpatialDebugHandle, UniSpatialDebugSnapshot } from '../../src/uni/app/types';
import {
  assertCanvasNonBlank,
  attachRuntimeGuards,
  getAppGlErrorCount,
  waitForAppSettled,
  waitFrames,
} from './helpers';

interface DiffusionDebugSnapshot {
  readonly viewMode: string;
  readonly glErrorCount: number;
  readonly atlasUploadCount: number;
  readonly recordCount: number;
  readonly kvSeqLen: number;
  readonly rafActive: boolean;
}

declare global {
  interface Window {
    __uniSpatialDebug?: UniSpatialDebugHandle;
    __sigmaSpatialDebug?: SigmaSpatialDebugHandle;
    __dorySpatialDebug?: DorySpatialDebugHandle;
    __diffusionSpatialDebug?: DiffusionSpatialDebugHandle;
    __TWOTOWER_TELEMETRY__?: TwoTowerTelemetrySnapshot;
    __tt209mSpatialDebug?: Tt209mSpatialDebugHandle;
  }
}

async function getUniDebug(page: Page): Promise<UniSpatialDebugSnapshot> {
  const snap = await page.evaluate(() => window.__uniSpatialDebug?.getSnapshot() ?? null);
  expect(snap, 'window.__uniSpatialDebug must be populated').not.toBeNull();
  return snap!;
}

async function getSigmaDebug(page: Page): Promise<SigmaSpatialDebugSnapshot> {
  const snap = await page.evaluate(() => window.__sigmaSpatialDebug?.getSnapshot() ?? null);
  expect(snap, 'window.__sigmaSpatialDebug must be populated').not.toBeNull();
  return snap!;
}

async function getDoryDebug(page: Page): Promise<DorySpatialDebugSnapshot> {
  const snap = await page.evaluate(() => window.__dorySpatialDebug?.getSnapshot() ?? null);
  expect(snap, 'window.__dorySpatialDebug must be populated').not.toBeNull();
  return snap!;
}

async function getDiffusionDebug(page: Page): Promise<DiffusionDebugSnapshot> {
  const snap = await page.evaluate(() => {
    const d = window.__diffusionSpatialDebug;
    if (!d) return null;
    return {
      viewMode: d.viewMode,
      glErrorCount: d.glErrorCount,
      atlasUploadCount: d.atlasUploadCount,
      recordCount: d.recordCount,
      kvSeqLen: d.kvSeqLen,
      rafActive: d.rafActive,
    };
  });
  expect(snap, 'window.__diffusionSpatialDebug must be populated').not.toBeNull();
  return snap!;
}

async function getTwoTowerTelemetry(page: Page): Promise<TwoTowerTelemetrySnapshot> {
  const tel = await page.evaluate(() => window.__TWOTOWER_TELEMETRY__ ?? null);
  expect(tel, 'window.__TWOTOWER_TELEMETRY__ must be populated').not.toBeNull();
  return tel!;
}

async function getTt209mDebug(page: Page): Promise<Tt209mSpatialDebugSnapshot> {
  const snap = await page.evaluate(() => window.__tt209mSpatialDebug?.getSnapshot() ?? null);
  expect(snap, 'window.__tt209mSpatialDebug must be populated').not.toBeNull();
  return snap!;
}

async function setRangeValue(locator: Locator, value: string): Promise<void> {
  await locator.evaluate((el: HTMLInputElement, nextVal: string) => {
    el.value = nextVal;
    el.dispatchEvent(new Event('input', { bubbles: true }));
  }, value);
}

test.describe('Stage 3 · Unified Playback UX, 30–40 Step Scaling & URL Deep-Links (All 7 Models)', () => {
  test.beforeEach(async ({ page }) => {
    await page.emulateMedia({ reducedMotion: 'no-preference' });
  });

  test('1. NLD-Uni (/uni/): BUG-1 Replay/Exact-Stop, Extended Horizon Streaming & Ball-Tree Deep-Link', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto('/uni/', { waitUntil: 'networkidle' });
    await waitForAppSettled(page, 'uni');

    const stepReadout = page.getByTestId('uni-dock-step-readout');
    const playBtn = page.getByTestId('uni-dock-play-pause');
    const loopBtn = page.getByTestId('uni-dock-loop-toggle');
    const streamBtn = page.getByTestId('uni-dock-stream-run');

    // Boot state: Step 5 / 5, ▶ Replay, Loop OFF, rafActive === false
    await expect(stepReadout).toHaveText('Step 5 / 5');
    await expect(playBtn).toHaveText('▶ Replay');
    await expect(playBtn).toHaveAttribute('aria-pressed', 'false');
    await expect(loopBtn).toHaveAttribute('aria-pressed', 'false');
    const bootDbg = await getUniDebug(page);
    expect(bootDbg.rafActive).toBe(false);
    expect(bootDbg.glErrorCount).toBe(0);

    // Click ▶ Replay -> immediate rewind to Step 1 / 5 (⏸ Pause) -> exact stop on arrival at Step 5 / 5
    await playBtn.click();
    await expect(stepReadout).toHaveText('Step 1 / 5');
    await expect(playBtn).toHaveText('⏸ Pause');
    await expect(playBtn).toHaveAttribute('aria-pressed', 'true');

    // Wait for arrival at Step 5 / 5 and confirm zero dead tick (playBtn & rafActive settle immediately on arrival)
    await expect(stepReadout).toHaveText('Step 5 / 5', { timeout: 10_000 });
    await expect(playBtn).toHaveText('▶ Replay', { timeout: 250 });
    await expect(playBtn).toHaveAttribute('aria-pressed', 'false');
    await expect.poll(async () => (await getUniDebug(page)).rafActive, { timeout: 1_500 }).toBe(false);

    // Extended horizon T2I N=16 non-blocking 1-step/tick streaming + clean cancellation
    await page.getByTestId('uni-sched-ref-16').click();
    await expect(streamBtn).toHaveAttribute('aria-pressed', 'true');
    await expect(streamBtn).toHaveText('⏹ Stop');
    await expect
      .poll(
        async () => {
          const text = (await stepReadout.textContent()) ?? '';
          const match = text.match(/^Step (\d+) \/ (\d+)$/);
          return match ? Number(match[1]) : 0;
        },
        { timeout: 6_000 },
      )
      .toBeGreaterThanOrEqual(3);
    await streamBtn.click();
    await expect(streamBtn).toHaveAttribute('aria-pressed', 'false');
    await expect(streamBtn).toHaveText('▶ Run');
    await waitForAppSettled(page, 'uni');

    // Extended Text DLM 40 tok non-blocking streaming + clean cancellation
    await page.getByTestId('uni-dock-task-understanding').click();
    await waitForAppSettled(page, 'uni');
    await page.getByTestId('uni-text-horizon-40').click();
    await expect(streamBtn).toHaveAttribute('aria-pressed', 'true');
    await expect
      .poll(
        async () => {
          const text = (await stepReadout.textContent()) ?? '';
          const match = text.match(/^Step (\d+) \/ (\d+)$/);
          return match ? Number(match[1]) : 0;
        },
        { timeout: 6_000 },
      )
      .toBeGreaterThanOrEqual(3);
    await streamBtn.click();
    await expect(streamBtn).toHaveAttribute('aria-pressed', 'false');
    await waitForAppSettled(page, 'uni');
    expect(await getAppGlErrorCount(page, 'uni')).toBe(0);

    // Deep-link ?view=ball_tree&step=2 + Ball-Tree stage ▶ Play / ⏸ Pause
    await page.goto('/uni/?view=ball_tree&step=2', { waitUntil: 'networkidle' });
    await waitForAppSettled(page, 'uni');
    const dlDbg = await getUniDebug(page);
    expect(dlDbg.viewMode).toBe('ball_tree');
    expect(dlDbg.glErrorCount).toBe(0);
    await expect(stepReadout).toHaveText('Step 3 / 5');

    const stagePlayBtn = page.getByTestId('uni-ball-tree-stage-play');
    const stageSlider = page.getByTestId('uni-stage-slider');
    await expect(stagePlayBtn).toHaveText('▶ Play');
    const initialStage = Number(await stageSlider.inputValue());
    await stagePlayBtn.click();
    await expect(stagePlayBtn).toHaveText('⏸ Pause');
    await expect(stagePlayBtn).toHaveAttribute('aria-pressed', 'true');
    await expect
      .poll(async () => Number(await stageSlider.inputValue()), { timeout: 10_000 })
      .not.toBe(initialStage);
    await stagePlayBtn.click();
    await expect(stagePlayBtn).toHaveText('▶ Play');
    await expect(stagePlayBtn).toHaveAttribute('aria-pressed', 'false');
    await waitForAppSettled(page, 'uni');
    expect((await getUniDebug(page)).glErrorCount).toBe(0);

    guards.assertClean();
  });

  test('2. Sigma (/sigma/): BUG-2a/2b 3D & 2D Replay, 40-Step Cooperative Formation, Steering 32 & Deep-Link', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto('/sigma/', { waitUntil: 'networkidle' });
    await waitForAppSettled(page, 'sigma');

    const winVal = page.getByTestId('sigma-clock-window-value');
    const stepVal = page.getByTestId('sigma-clock-step-value');
    const playBtn = page.getByTestId('sigma-dock-play-step');
    const loopBtn = page.getByTestId('sigma-dock-loop-toggle');
    const stepFwdBtn = page.getByTestId('sigma-dock-step-forward');
    const canvas = page.getByTestId('sigma-webgl-canvas');

    // Boot: W1/1 MAP, ▶ Replay, Loop OFF, rafActive === false
    await expect(winVal).toHaveText('W1/1');
    await expect(stepVal).toContainText('MAP');
    await expect(playBtn).toHaveText('▶ Replay');
    await expect(playBtn).toHaveAttribute('aria-pressed', 'false');
    await expect(loopBtn).toHaveAttribute('aria-pressed', 'false');
    const bootDbg = await getSigmaDebug(page);
    expect(bootDbg.rafActive).toBe(false);
    expect(bootDbg.glErrorCount).toBe(0);

    // BUG-2a: Click ▶ Replay on 3D View 1 -> rewinds to S0, plays to MAP, exact stop (rafActive === false)
    await playBtn.click();
    await expect(stepVal).toContainText('S0/');
    await expect(playBtn).toHaveText('Pause');
    await expect(playBtn).toHaveAttribute('aria-pressed', 'true');
    await expect(stepVal).toContainText('MAP', { timeout: 8_000 });
    await expect(playBtn).toHaveText('▶ Replay', { timeout: 250 });
    await expect(playBtn).toHaveAttribute('aria-pressed', 'false');
    await expect.poll(async () => (await getSigmaDebug(page)).rafActive, { timeout: 1_500 }).toBe(false);

    // BUG-2b: Switch to 2D View 5 (masks) -> click ▶ Replay -> replays without mutating windowIndex or waking WebGL2 RAF
    await page.getByTestId('sigma-view-tab-masks').click();
    await waitForAppSettled(page, 'sigma');
    await expect(winVal).toHaveText('W1/1');
    expect((await getSigmaDebug(page)).rafActive).toBe(false);

    await playBtn.click();
    await expect(stepVal).toContainText('S0/');
    await expect(winVal).toHaveText('W1/1');
    expect((await getSigmaDebug(page)).rafActive).toBe(false);

    // Wait for mid-replay step >= S1 while confirming windowIndex stays W1/1 and WebGL2 RAF stays idle
    await expect(stepVal).toContainText(/S[1-3]\//, { timeout: 4_000 });
    await expect(winVal).toHaveText('W1/1');
    expect((await getSigmaDebug(page)).rafActive).toBe(false);

    await expect(stepVal).toContainText('MAP', { timeout: 8_000 });
    await expect(playBtn).toHaveText('▶ Replay', { timeout: 250 });
    await expect(winVal).toHaveText('W1/1');
    expect((await getSigmaDebug(page)).rafActive).toBe(false);

    // Select Steps = 40, step Mode A cooperatively -> View 4 Formation renders cleanly with 0 errors
    await page.getByTestId('sigma-ctrl-num-steps-40').click();
    await expect(page.getByTestId('sigma-ctrl-num-steps-40')).toHaveAttribute('aria-pressed', 'true');
    await stepFwdBtn.click();
    await expect(winVal).toHaveText('W2/2', { timeout: 15_000 });
    await expect.poll(async () => (await getSigmaDebug(page)).modeARunning ?? false, { timeout: 5_000 }).toBe(
      false,
    );
    await expect(page.getByTestId('sigma-clock-step-slider')).toHaveAttribute('max', '40');

    await page.getByTestId('sigma-view-tab-formation').click();
    await waitForAppSettled(page, 'sigma');
    await assertCanvasNonBlank(canvas, 'Sigma View 4 Formation after 40-step cooperative Mode A');
    expect((await getSigmaDebug(page)).glErrorCount).toBe(0);

    // Switch to View 3 (Steering) and select 32 CRN steps
    await page.getByTestId('sigma-view-tab-steering').click();
    await waitForAppSettled(page, 'sigma');
    await page.getByTestId('sigma-ctrl-crn-steps-32').click();
    await waitForAppSettled(page, 'sigma');
    await expect(page.getByTestId('sigma-ctrl-crn-steps-32')).toHaveAttribute('aria-pressed', 'true');
    const steerDbg = await getSigmaDebug(page);
    expect(steerDbg.steeringCrnSteps).toBe(32);
    expect(steerDbg.glErrorCount).toBe(0);
    await assertCanvasNonBlank(canvas, 'Sigma View 3 Steering 32 CRN steps');

    // Deep-link ?view=formation&step=2
    await page.goto('/sigma/?view=formation&step=2', { waitUntil: 'networkidle' });
    await waitForAppSettled(page, 'sigma');
    const dlDbg = await getSigmaDebug(page);
    expect(dlDbg.viewId).toBe('formation');
    expect(dlDbg.glErrorCount).toBe(0);
    expect(dlDbg.rafActive).toBe(false);
    await expect(page.getByTestId('sigma-clock-step-slider')).toHaveValue('2');
    await expect(stepVal).toContainText('S2/');

    guards.assertClean();
  });

  test('3. Nano (/): BUG-3 Bookend Play, 24/36 Micro-Scrubber, Single-Row Pills & AR Horizon 40 Tail-Window', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    async function assertVisiblePillsSingleRow(expectedCount: number, context: string): Promise<void> {
      const stats = await page.locator('#gqa-step-pills .gqa-step-pill').evaluateAll((els) => {
        const visible = els.filter((el) => {
          const htmlEl = el as HTMLElement;
          return !htmlEl.hidden && getComputedStyle(htmlEl).display !== 'none';
        });
        const ys = visible.map((el) => Math.round(el.getBoundingClientRect().top));
        return {
          count: visible.length,
          minY: ys.length ? Math.min(...ys) : 0,
          maxY: ys.length ? Math.max(...ys) : 0,
        };
      });
      expect(stats.count, `${context}: visible pill count`).toBe(expectedCount);
      expect(stats.maxY - stats.minY, `${context}: all pills must sit on 1 single row`).toBeLessThanOrEqual(4);
    }

    // Deep-link /?view=cutaway_embedding&step=1
    await page.goto('/?view=cutaway_embedding&step=1', { waitUntil: 'networkidle' });
    await waitForAppSettled(page, 'nano');
    await assertVisiblePillsSingleRow(4, 'Nano Embedding cutaway');
    await expect(page.locator('#gqa-step-pills [data-gqa-step="1"]')).toHaveAttribute('aria-selected', 'true');

    const playBtn = page.locator('#gqa-step-play');
    const scrub = page.locator('#gqa-step-scrub');
    const subReadout = page.locator('#gqa-step-sub-readout');

    await playBtn.click();
    await expect(playBtn).toHaveText('❚❚ Pause');
    await expect(playBtn).toHaveAttribute('aria-pressed', 'true');
    // Continuous advance: wait for active stage to progress beyond step 1
    await expect(page.locator('#gqa-step-pills [data-gqa-step="2"]')).toHaveAttribute('aria-selected', 'true', {
      timeout: 4_000,
    });

    // Scrub #gqa-step-scrub -> verifies Sub X/24 and auto-pauses
    await setRangeValue(scrub, '0.45');
    await waitFrames(page, 2);
    await expect(subReadout).toHaveText(/^Sub \d+\/24$/);
    await expect(playBtn).toHaveText('▶ Play');
    await expect(playBtn).toHaveAttribute('aria-pressed', 'false');

    // Deep-link /?view=cutaway_output&step=2
    await page.goto('/?view=cutaway_output&step=2', { waitUntil: 'networkidle' });
    await waitForAppSettled(page, 'nano');
    await assertVisiblePillsSingleRow(6, 'Nano Output cutaway');
    await expect(page.locator('#gqa-step-pills [data-gqa-step="2"]')).toHaveAttribute('aria-selected', 'true');

    await playBtn.click();
    await expect(playBtn).toHaveText('❚❚ Pause');
    await expect(playBtn).toHaveAttribute('aria-pressed', 'true');
    await expect(page.locator('#gqa-step-pills [data-gqa-step="3"]')).toHaveAttribute('aria-selected', 'true', {
      timeout: 4_000,
    });

    await setRangeValue(scrub, '0.62');
    await waitFrames(page, 2);
    await expect(subReadout).toHaveText(/^Sub \d+\/36$/);
    await expect(playBtn).toHaveText('▶ Play');
    await expect(playBtn).toHaveAttribute('aria-pressed', 'false');

    // Switch to AR Decode, select Horizon 40, play/step past T = 17+, inspect GQA cutaway (`Win t...`)
    await page.locator('#exec-mode-decode').click();
    await waitFrames(page, 3);
    const horizon40 = page.getByTestId('ar-horizon-40');
    await expect(horizon40).toBeVisible();
    await horizon40.click();
    await expect(horizon40).toHaveAttribute('aria-pressed', 'true');

    const tokenVal = page.locator('#token-value');
    const arPlayBtn = page.getByTestId('ar-play-toggle');
    await arPlayBtn.click();
    await expect(arPlayBtn).toHaveText('❚❚ Pause');
    await expect(arPlayBtn).toHaveAttribute('aria-pressed', 'true');

    const readTokenCount = async (): Promise<number> => {
      const txt = (await tokenVal.textContent()) ?? '';
      const m = txt.match(/(\d+)\s*\/\s*40/);
      return m ? Number(m[1]) : 0;
    };

    // Confirm real-time AR Play advances non-blockingly, then pause and finish fast to T >= 18
    await expect.poll(readTokenCount, { timeout: 4_000 }).toBeGreaterThanOrEqual(6);
    await arPlayBtn.click();
    await expect(arPlayBtn).toHaveAttribute('aria-pressed', 'false');

    const greedyBtn = page.getByTestId('ar-step-greedy');
    while ((await readTokenCount()) < 18) {
      await greedyBtn.click();
    }
    expect(await readTokenCount()).toBeGreaterThanOrEqual(18);

    // Inspect GQA cutaway at T >= 18 -> strictly 6 pills on 1 row + `Win t...` tail window + non-blank canvas
    await page.locator('button[data-mode="cutaway_gqa"]').click();
    await waitForAppSettled(page, 'nano');
    await assertVisiblePillsSingleRow(6, 'Nano GQA cutaway at AR T>=18');
    await expect(page.locator('#gqa-formula-coord')).toContainText('Win t');
    await assertCanvasNonBlank(page.locator('#gl-canvas'), 'Nano GQA cutaway at AR T>=18');

    guards.assertClean();
  });

  test('4. Dory (/dory/): BUG-4 Exact Stop + Loop, SwiGLU 36-Step Reveal, S_max=64 Streaming & Deep-Link', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto('/dory/', { waitUntil: 'networkidle' });
    await waitForAppSettled(page, 'dory');

    const playBtn = page.getByTestId('dory-dock-play-pause');
    const loopBtn = page.getByTestId('dory-dock-loop-toggle');
    const stepReadout = page.getByTestId('dory-dock-step-readout');

    // Execute 1 extra step so trajectory has 3 steps (Step 3 / 3) for multi-tick playback verification
    await page.getByTestId('dory-dock-execute-step').click();
    await waitForAppSettled(page, 'dory');
    await expect(stepReadout).toHaveText('Step 3 / 3');
    await expect(playBtn).toHaveText('▶ Replay');
    await expect(loopBtn).toHaveAttribute('aria-pressed', 'false');
    expect((await getDoryDebug(page)).rafActive).toBe(false);

    // BUG-4: Click ▶ Replay -> immediate rewind to Step 1 / 3 -> exact stop on final tick (zero dead tick)
    await playBtn.click();
    await expect(stepReadout).toContainText('Step 1 / 3');
    await expect(playBtn).toHaveText('⏸ Pause');
    await expect(playBtn).toHaveAttribute('aria-pressed', 'true');

    await expect(stepReadout).toHaveText('Step 3 / 3', { timeout: 6_000 });
    await expect(playBtn).toHaveText('▶ Replay', { timeout: 250 });
    await expect(playBtn).toHaveAttribute('aria-pressed', 'false');
    await expect.poll(async () => (await getDoryDebug(page)).rafActive, { timeout: 1_500 }).toBe(false);

    // Opt-in Loop toggle
    await loopBtn.click();
    await expect(loopBtn).toHaveAttribute('aria-pressed', 'true');
    await loopBtn.click();
    await expect(loopBtn).toHaveAttribute('aria-pressed', 'false');

    // View 4 (swiglu): dory-swiglu-reveal-play -> 100% -> 0% rewind, smooth advance, 0 extra atlas uploads, manual pause
    await page.getByTestId('dory-view-tab-swiglu').click();
    await waitForAppSettled(page, 'dory');

    const swigluPlayBtn = page.getByTestId('dory-swiglu-reveal-play');
    const swigluSlider = page.getByTestId('dory-swiglu-reveal-slider');
    const uploadsBeforeSwiglu = (await getDoryDebug(page)).atlasUploadCount;
    expect(Number(await swigluSlider.inputValue())).toBeCloseTo(1, 2);

    await swigluPlayBtn.click();
    await expect(swigluPlayBtn).toHaveText('⏸ Pause');
    await expect(swigluPlayBtn).toHaveAttribute('aria-pressed', 'true');
    expect(Number(await swigluSlider.inputValue())).toBeLessThan(0.15);

    await expect
      .poll(async () => Number(await swigluSlider.inputValue()), { timeout: 4_000 })
      .toBeGreaterThanOrEqual(0.15);
    expect((await getDoryDebug(page)).atlasUploadCount).toBe(uploadsBeforeSwiglu);

    // Manual slider input auto-pauses cleanly with 0 extra atlas uploads
    await setRangeValue(swigluSlider, '0.5');
    await waitForAppSettled(page, 'dory');
    await expect(swigluPlayBtn).toHaveText('▶ Play');
    await expect(swigluPlayBtn).toHaveAttribute('aria-pressed', 'false');
    expect((await getDoryDebug(page)).atlasUploadCount).toBe(uploadsBeforeSwiglu);
    expect((await getDoryDebug(page)).rafActive).toBe(false);

    // S_max = 64 + non-blocking +10 streaming decode + Stop cancellation
    await page.getByTestId('dory-dock-horizon-64').click();
    await waitForAppSettled(page, 'dory');
    await expect(page.getByTestId('dory-dock-horizon-64')).toHaveAttribute('aria-pressed', 'true');

    const lenBeforeStream = (await getDoryDebug(page)).committedLen;
    const stream10Btn = page.getByTestId('dory-dock-stream-10');
    await stream10Btn.click();
    await expect(stream10Btn).toHaveAttribute('aria-pressed', 'true');
    await expect(stream10Btn).toContainText('Stop');
    await expect
      .poll(async () => (await getDoryDebug(page)).committedLen, { timeout: 6_000 })
      .toBeGreaterThanOrEqual(lenBeforeStream + 2);

    // Cancel cleanly mid-stream
    await stream10Btn.click();
    await expect(stream10Btn).toHaveAttribute('aria-pressed', 'false');
    await expect(stream10Btn).toHaveText('+10');
    await waitForAppSettled(page, 'dory');
    expect((await getDoryDebug(page)).glErrorCount).toBe(0);

    // Deep-link ?view=gqa_rope&step=1
    await page.goto('/dory/?view=gqa_rope&step=1', { waitUntil: 'networkidle' });
    await waitForAppSettled(page, 'dory');
    const dlDbg = await getDoryDebug(page);
    expect(dlDbg.viewMode).toBe('gqa_rope');
    expect(dlDbg.glErrorCount).toBe(0);
    expect(dlDbg.rafActive).toBe(false);
    await expect(stepReadout).toContainText('Step 2 /');

    guards.assertClean();
  });

  test('5. Diffusion (/diffusion/): Timeline Streaming/Replay, Horizon 40 Tail Window, 36-Sub-Step, SwiGLU Play & Deep-Link', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto('/diffusion/', { waitUntil: 'networkidle' });
    await waitForAppSettled(page, 'diffusion');

    const tlPlayBtn = page.getByTestId('diffusion-timeline-play');
    const tlScrubLabel = page.getByTestId('diffusion-timeline-scrub-label');

    // Timeline Play from Prefill #0 -> non-blocking 1-step/tick streaming -> Pause -> ▶ Replay rewinds & exact stops
    await expect(tlScrubLabel).toHaveText('1/1');
    await expect(tlPlayBtn).toHaveText('▶ Play');
    await tlPlayBtn.click();
    await expect(tlPlayBtn).toHaveText('⏸ Pause');
    await expect(tlPlayBtn).toHaveAttribute('aria-pressed', 'true');
    await expect
      .poll(async () => (await getDiffusionDebug(page)).recordCount, { timeout: 6_000 })
      .toBeGreaterThanOrEqual(3);

    await tlPlayBtn.click();
    await expect(tlPlayBtn).toHaveAttribute('aria-pressed', 'false');
    await expect(tlPlayBtn).toHaveText('▶ Replay');
    const totalAfterStream = (await getDiffusionDebug(page)).recordCount;

    // ▶ Replay rewinds to #0 (1/N) and stops cleanly at N/N
    await tlPlayBtn.click();
    await expect(tlScrubLabel).toHaveText(`1/${totalAfterStream}`);
    await expect(tlPlayBtn).toHaveText('⏸ Pause');
    await expect(tlScrubLabel).toHaveText(`${totalAfterStream}/${totalAfterStream}`, { timeout: 8_000 });
    await expect(tlPlayBtn).toHaveText('▶ Replay', { timeout: 250 });
    await expect(tlPlayBtn).toHaveAttribute('aria-pressed', 'false');
    await waitForAppSettled(page, 'diffusion');

    // Horizon 40 + Run -> View 2 (gqa_rope) -> verify `Keys 15..46 of 47` tail window
    await page.getByTestId('diffusion-reset-btn').click();
    await waitForAppSettled(page, 'diffusion');
    await page.getByTestId('diffusion-horizon-40').click();
    await expect(page.getByTestId('diffusion-horizon-40')).toHaveAttribute('aria-pressed', 'true');
    await page.getByTestId('diffusion-run-btn').click();
    await waitForAppSettled(page, 'diffusion');

    await page.getByTestId('diffusion-view-gqa_rope').click();
    await waitForAppSettled(page, 'diffusion');
    await expect(page.locator('body')).toContainText('Keys 15..46 of 47');
    expect((await getDiffusionDebug(page)).glErrorCount).toBe(0);

    // Cutaway diffusion-stepper-play + 36-sub-step scrubber (`Sub X/36`)
    const stepperPlayBtn = page.getByTestId('diffusion-stepper-play');
    const stepperSubSlider = page.getByTestId('diffusion-stepper-substep');
    const stepperSubLabel = page.getByTestId('diffusion-stepper-substep-label');
    const initialSubLabel = (await stepperSubLabel.textContent()) ?? '';
    await stepperPlayBtn.click();
    await expect(stepperPlayBtn).toHaveAttribute('aria-pressed', 'true');
    await expect
      .poll(async () => (await stepperSubLabel.textContent()) ?? '', { timeout: 4_000 })
      .not.toBe(initialSubLabel);
    await expect(stepperSubLabel).toHaveText(/^Sub \d+\/36$/);

    await setRangeValue(stepperSubSlider, '17');
    await expect(stepperSubLabel).toHaveText('Sub 18/36');
    await expect(stepperPlayBtn).toHaveAttribute('aria-pressed', 'false');

    // View 3 (swiglu): diffusion-swiglu-play rewinds 100% -> 0%, smooth advance, 0 extra atlas uploads
    await page.getByTestId('diffusion-view-swiglu').click();
    await waitForAppSettled(page, 'diffusion');
    const uploadsBeforeSwiglu = (await getDiffusionDebug(page)).atlasUploadCount;
    const swigluPlayBtn = page.getByTestId('diffusion-swiglu-play');
    const swigluSlider = page.getByTestId('diffusion-swiglu-reveal');
    expect(Number(await swigluSlider.inputValue())).toBeGreaterThanOrEqual(99);

    await swigluPlayBtn.click();
    await expect(swigluPlayBtn).toHaveText('⏸ Pause');
    await expect(swigluPlayBtn).toHaveAttribute('aria-pressed', 'true');
    expect(Number(await swigluSlider.inputValue())).toBeLessThan(20);

    await expect
      .poll(async () => Number(await swigluSlider.inputValue()), { timeout: 4_000 })
      .toBeGreaterThanOrEqual(15);
    await swigluPlayBtn.click();
    await expect(swigluPlayBtn).toHaveText('▶ Play');
    await expect(swigluPlayBtn).toHaveAttribute('aria-pressed', 'false');
    await waitForAppSettled(page, 'diffusion');
    expect((await getDiffusionDebug(page)).atlasUploadCount).toBe(uploadsBeforeSwiglu);
    expect((await getDiffusionDebug(page)).glErrorCount).toBe(0);

    // Deep-link ?view=gqa_rope&step=3
    await page.goto('/diffusion/?view=gqa_rope&step=3', { waitUntil: 'networkidle' });
    await waitForAppSettled(page, 'diffusion');
    const dlDbg = await getDiffusionDebug(page);
    expect(dlDbg.viewMode).toBe('gqa_rope');
    expect(dlDbg.glErrorCount).toBe(0);
    expect(dlDbg.rafActive).toBe(false);
    await expect(page.locator('.df-stepper-pills button').nth(3)).toHaveAttribute('aria-pressed', 'true');

    guards.assertClean();
  });

  test('6. TwoTower (/twotower/): Deep-Link paired_gqa#3, 36-Sub-Step Scrubber, Timeline Replay & KV 64 Streaming', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto('/twotower/?view=paired_gqa&step=3', { waitUntil: 'networkidle' });
    await waitForAppSettled(page, 'twotower');

    const bootTel = await getTwoTowerTelemetry(page);
    expect(bootTel.viewMode).toBe('paired_gqa');
    expect(bootTel.recordIndex).toBe(3);
    expect(bootTel.glErrorCount).toBe(0);
    expect(bootTel.rafActive).toBe(false);

    // Scrub 36-sub-step scrubber (`Sub 1/36..36/36`)
    const subScrub = page.getByTestId('stepper-sub-scrubber');
    const subReadout = page.getByTestId('stepper-sub-readout');
    await setRangeValue(subScrub, '0');
    await expect(subReadout).toHaveText('Sub 1/36');
    await setRangeValue(subScrub, '17');
    await expect(subReadout).toHaveText('Sub 18/36');
    await setRangeValue(subScrub, '35');
    await expect(subReadout).toHaveText('Sub 36/36');

    // Timeline ▶ Replay auto-rewinds #0 -> #3 and exact-stops
    const tlPlayBtn = page.getByTestId('tt-timeline-play');
    await expect(tlPlayBtn).toHaveText('▶ Replay');
    await expect(tlPlayBtn).toHaveAttribute('aria-pressed', 'false');

    await tlPlayBtn.click();
    await expect.poll(async () => (await getTwoTowerTelemetry(page)).recordIndex, { timeout: 1_500 }).toBe(0);
    await expect(tlPlayBtn).toHaveText('⏸ Pause');
    await expect(tlPlayBtn).toHaveAttribute('aria-pressed', 'true');

    await expect.poll(async () => (await getTwoTowerTelemetry(page)).recordIndex, { timeout: 6_000 }).toBe(3);
    await expect(tlPlayBtn).toHaveText('▶ Replay', { timeout: 250 });
    await expect(tlPlayBtn).toHaveAttribute('aria-pressed', 'false');
    await waitForAppSettled(page, 'twotower');
    expect((await getTwoTowerTelemetry(page)).timelinePlaying).toBe(false);

    // Select KV 64 horizon preset + non-blocking streaming from Prefill #0
    const kvSelect = page.getByTestId('sp-kv-horizon-select');
    await kvSelect.selectOption('64');
    await waitForAppSettled(page, 'twotower');

    const kv64Tel = await getTwoTowerTelemetry(page);
    expect(kv64Tel.kvCapacity).toBe(64);
    expect(kv64Tel.recordIndex).toBe(0);
    await expect(tlPlayBtn).toHaveText('▶ Play');

    await tlPlayBtn.click();
    await expect(tlPlayBtn).toHaveText('⏸ Pause');
    await expect(tlPlayBtn).toHaveAttribute('aria-pressed', 'true');
    await expect
      .poll(async () => (await getTwoTowerTelemetry(page)).recordIndex, { timeout: 6_000 })
      .toBeGreaterThanOrEqual(2);

    await tlPlayBtn.click();
    await expect(tlPlayBtn).toHaveAttribute('aria-pressed', 'false');
    await waitForAppSettled(page, 'twotower');
    expect((await getTwoTowerTelemetry(page)).glErrorCount).toBe(0);

    guards.assertClean();
  });

  test('7. TT209M (/tt209m/): Deep-Link Samplers B12->B15 Exact Stop, View 5 Repair Play/Loop & Mini Sim 40 Steps', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto('/tt209m/?view=samplers&step=12', { waitUntil: 'networkidle' });
    await expect.poll(async () => (await getTt209mDebug(page)).tracesLoaded, { timeout: 10_000 }).toBe(true);
    await waitForAppSettled(page, 'tt209m');

    const bootDbg = await getTt209mDebug(page);
    expect(bootDbg.viewId).toBe('samplers');
    expect(bootDbg.glErrorCount).toBe(0);

    const smpPlayBtn = page.getByTestId('tt209m-ctrl-smp-play');
    const smpSlider = page.getByTestId('tt209m-ctrl-smp-block');
    await expect(smpSlider).toHaveValue('12');
    await expect(smpPlayBtn).toHaveText('▶ Play');

    // Click Play -> advances B12 -> B15 and exact-stops at B15
    await smpPlayBtn.click();
    await expect(smpPlayBtn).toHaveText('⏸ Pause');
    await expect(smpPlayBtn).toHaveAttribute('aria-pressed', 'true');
    await expect(smpSlider).toHaveValue('15', { timeout: 6_000 });
    await expect(smpPlayBtn).toHaveText('▶ Replay', { timeout: 250 });
    await expect(smpPlayBtn).toHaveAttribute('aria-pressed', 'false');
    await expect(page.locator('.tt209m-dock-field b')).toHaveText('B15');

    // View 5 (repair) Play / Loop
    await page.getByTestId('tt209m-view-tab-repair').click();
    await waitForAppSettled(page, 'tt209m');

    const repairPlayBtn = page.getByTestId('tt209m-ctrl-e3a-play');
    const repairLoopBtn = page.getByTestId('tt209m-ctrl-e3a-loop');
    const repairSlider = page.getByTestId('tt209m-ctrl-e3a-step');
    await expect(repairLoopBtn).toHaveAttribute('aria-pressed', 'false');
    await repairLoopBtn.click();
    await expect(repairLoopBtn).toHaveAttribute('aria-pressed', 'true');
    await repairLoopBtn.click();
    await expect(repairLoopBtn).toHaveAttribute('aria-pressed', 'false');

    const initialRepairStep = Number(await repairSlider.inputValue());
    await repairPlayBtn.click();
    await expect(repairPlayBtn).toHaveText('⏸ Pause');
    await expect(repairPlayBtn).toHaveAttribute('aria-pressed', 'true');
    await expect
      .poll(async () => Number(await repairSlider.inputValue()), { timeout: 4_000 })
      .not.toBe(initialRepairStep);
    await repairPlayBtn.click();
    await expect(repairPlayBtn).toHaveAttribute('aria-pressed', 'false');

    // Research Drawer -> Mini Sim (T3) -> 40 steps -> scrub & Play cleanly
    await page.getByTestId('tt209m-drawer-toggle').click();
    await page.getByTestId('tt209m-drawer-tab-sim').click();

    const mini40Btn = page.getByTestId('tt209m-mini-steps-40');
    await expect(mini40Btn).toBeVisible();
    await mini40Btn.click();
    await expect(mini40Btn).toHaveAttribute('aria-pressed', 'true');

    const miniSlider = page.getByTestId('tt209m-mini-step-slider');
    const miniPlayBtn = page.getByTestId('tt209m-mini-play');
    await expect(miniSlider).toHaveAttribute('max', '39');
    await expect(page.getByTestId('tt209m-mini-trajectory-readout')).not.toBeEmpty();

    await setRangeValue(miniSlider, '15');
    await expect(page.locator('[data-mini-step-label]')).toHaveText('16/40');

    await miniPlayBtn.click();
    await expect(miniPlayBtn).toHaveText('⏸ Pause');
    await expect(miniPlayBtn).toHaveAttribute('aria-pressed', 'true');
    await expect
      .poll(async () => Number(await miniSlider.inputValue()), { timeout: 4_000 })
      .toBeGreaterThan(15);
    await miniPlayBtn.click();
    await expect(miniPlayBtn).toHaveText('▶ Play');
    await expect(miniPlayBtn).toHaveAttribute('aria-pressed', 'false');

    await waitForAppSettled(page, 'tt209m');
    const endDbg = await getTt209mDebug(page);
    expect(endDbg.glErrorCount).toBe(0);
    expect(endDbg.rafActive).toBe(false);

    guards.assertClean();
  });
});
