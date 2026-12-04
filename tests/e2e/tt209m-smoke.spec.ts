import { expect, test, type Locator, type Page } from '@playwright/test';
import { PAGES_BASE_PATH, PAGES_BASE_URL, ROOT_BASE_URL } from '../../playwright.config';
import type { Tt209mSpatialDebugSnapshot } from '../../src/tt209m/app/types';
import type { Tt209mViewId } from '../../src/tt209m/types';
import {
  assertCanvasNonBlank,
  assertCleanUiStrings,
  attachRuntimeGuards,
  getAppCanvasLocator,
  getAppGlErrorCount,
  waitForAppSettled,
  waitFrames,
} from './helpers';

const waitForTt209mSettled = (page: Page) => waitForAppSettled(page, 'tt209m');

async function getTt209mDebug(page: Page): Promise<Tt209mSpatialDebugSnapshot> {
  const snapshot = await page.evaluate(() => {
    const d = window.__tt209mSpatialDebug;
    return d ? d.getSnapshot() : null;
  });
  expect(snapshot, 'window.__tt209mSpatialDebug must be populated').not.toBeNull();
  return snapshot!;
}

async function assertSvgNonEmpty(svg: Locator, label: string): Promise<void> {
  await expect(svg, `${label}: SVG must be visible`).toBeVisible();
  const box = await svg.boundingBox();
  expect(box, `${label}: SVG must have a bounding box`).not.toBeNull();
  expect(box!.width, `${label}: SVG width > 80px`).toBeGreaterThan(80);
  expect(box!.height, `${label}: SVG height > 40px`).toBeGreaterThan(40);
  const childCount = await svg.locator('*').count();
  expect(childCount, `${label}: SVG must contain rendered primitives`).toBeGreaterThan(3);
}

const VIEWS_3D: readonly Tt209mViewId[] = [
  'macro',
  'splicing',
  'bridge_dct',
  'mbe_rollback',
] as const;

const VIEWS_2D: readonly {
  readonly id: Tt209mViewId;
  readonly containerTestId: string;
  readonly svgTestIds: readonly string[];
}[] = [
  {
    id: 'repair',
    containerTestId: 'tt209m-view-repair',
    svgTestIds: ['tt209m-e3a-margins-svg', 'tt209m-e3a-unmask-svg', 'tt209m-e3b-crb-svg'],
  },
  {
    id: 'samplers',
    containerTestId: 'tt209m-view-samplers',
    svgTestIds: ['tt209m-samplers-block0-svg'],
  },
  {
    id: 'scoreboard',
    containerTestId: 'tt209m-view-scoreboard',
    svgTestIds: ['tt209m-training-curves-svg', 'tt209m-wsd-scaling-svg'],
  },
] as const;

test.describe('Small TwoTower 209M (4+2 Arms) · Chromium WebGL2 E2E Suite', () => {
  test('1. Boot & Budget (/tt209m/): Non-Blank WebGL2, 0 GL Errors, Idle-RAF, <= 12 MiB RAM, <= 512 KiB Atlas & Lazy Traces', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/tt209m/`, { waitUntil: 'networkidle' });
    await waitForTt209mSettled(page);

    await expect(page.getByTestId('tt209m-app-root')).toBeVisible();
    await expect(page.getByTestId('tt209m-app-shell')).toBeVisible();
    await expect(page.getByTestId('tt209m-3d-stage')).toBeVisible();
    await expect(page.getByTestId('tt209m-2d-stage')).toBeHidden();
    await expect(page.getByTestId('tt209m-webgl-fallback')).toBeHidden();

    const canvas = getAppCanvasLocator(page, 'tt209m');
    await expect(canvas).toBeVisible();
    await assertCanvasNonBlank(canvas, 'Root /tt209m/ Macro initial frame');
    expect(await getAppGlErrorCount(page, 'tt209m')).toBe(0);

    await expect
      .poll(async () => (await getTt209mDebug(page)).tracesLoaded, { timeout: 6000 })
      .toBe(true);
    await waitForTt209mSettled(page);

    const dbg = await getTt209mDebug(page);
    expect(dbg.viewId).toBe('macro');
    expect(dbg.viewKind).toBe('3d');
    expect(dbg.activeArmId).toBe('arm3_dilution');
    expect(dbg.glErrorCount).toBe(0);
    expect(dbg.rafActive).toBe(false);
    expect(dbg.drawerOpen).toBe(false);
    expect(dbg.tourActive).toBe(false);
    expect(dbg.memoryWithin12MiB).toBe(true);
    expect(dbg.atlasByteLength).toBeGreaterThan(0);
    expect(dbg.atlasByteLength).toBeLessThanOrEqual(512 * 1024);

    assertCleanUiStrings(await page.locator('body').textContent(), 'Root /tt209m/ body');
    expect(guards.loadedJsAssets.length).toBeGreaterThanOrEqual(2);
    expect(guards.loadedCssAssets.length).toBeGreaterThan(0);
    guards.assertClean();
  });

  test('2. All 7 Views & Idle-RAF Discipline (3D Orbit Dedup + Native 2D SVGs with 0 B Atlas)', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/tt209m/`, { waitUntil: 'networkidle' });
    await waitForTt209mSettled(page);

    const canvas = getAppCanvasLocator(page, 'tt209m');

    for (const viewId of VIEWS_3D) {
      await page.getByTestId(`tt209m-view-tab-${viewId}`).click();
      await waitForTt209mSettled(page);

      const dbg = await getTt209mDebug(page);
      expect(dbg.viewId).toBe(viewId);
      expect(dbg.viewKind).toBe('3d');
      expect(dbg.glErrorCount).toBe(0);
      expect(dbg.rafActive).toBe(false);
      expect(dbg.atlasByteLength).toBeGreaterThan(0);
      expect(dbg.atlasByteLength).toBeLessThanOrEqual(512 * 1024);

      await assertCanvasNonBlank(canvas, `3D View ${viewId}`);
      assertCleanUiStrings(
        await page.getByTestId('tt209m-telemetry-card').textContent(),
        `Telemetry card on ${viewId}`,
      );
    }

    // Orbit-drag on View 4 must NOT re-upload the RG32F atlas
    const beforeOrbit = await getTt209mDebug(page);
    const box = await canvas.boundingBox();
    expect(box).not.toBeNull();
    const cx = box!.x + box!.width * 0.5;
    const cy = box!.y + box!.height * 0.5;
    await page.mouse.move(cx - 25, cy - 10);
    await waitFrames(page, 2);
    await page.mouse.down();
    await page.mouse.move(cx + 55, cy + 12, { steps: 5 });
    await page.mouse.up();
    await waitForTt209mSettled(page);

    const afterOrbit = await getTt209mDebug(page);
    expect(afterOrbit.atlasKey).toBe(beforeOrbit.atlasKey);
    expect(afterOrbit.atlasUploadCount).toBe(beforeOrbit.atlasUploadCount);
    expect(afterOrbit.rafActive).toBe(false);

    // Native 2D Views 5-7
    for (const view of VIEWS_2D) {
      await page.getByTestId(`tt209m-view-tab-${view.id}`).click();
      await waitForTt209mSettled(page);

      const dbg = await getTt209mDebug(page);
      expect(dbg.viewId).toBe(view.id);
      expect(dbg.viewKind).toBe('2d');
      expect(dbg.rafActive).toBe(false);
      expect(dbg.atlasByteLength).toBe(0);
      expect(dbg.glErrorCount).toBe(0);

      await expect(page.getByTestId('tt209m-3d-stage')).toBeHidden();
      await expect(page.getByTestId('tt209m-2d-stage')).toBeVisible();
      const container = page.getByTestId(view.containerTestId);
      await expect(container).toBeVisible();

      for (const svgId of view.svgTestIds) {
        await assertSvgNonEmpty(page.getByTestId(svgId), `View ${view.id} (${svgId})`);
      }
      assertCleanUiStrings(await container.textContent(), `Native 2D View ${view.id}`);
    }

    guards.assertClean();
  });

  test('3. Scientific Controls & Real-Checkpoint Highlights (26x Sinks, Case B Bridge, MBE Rollback, Canaries, EXPLORATORY & 0 B)', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/tt209m/`, { waitUntil: 'networkidle' });
    await waitForTt209mSettled(page);
    await expect
      .poll(async () => (await getTt209mDebug(page)).tracesLoaded, { timeout: 6000 })
      .toBe(true);

    // Splicing 26x sink check: Arm 3 (0.44%) vs Arm 1 (11.54%)
    await page.getByTestId('tt209m-view-tab-splicing').click();
    await waitForTt209mSettled(page);
    const tel = page.getByTestId('tt209m-telemetry-card');
    await expect(tel).toContainText('0.44%');
    await expect(tel).toContainText('11.54%');
    await page.getByTestId('tt209m-ctrl-e1b-toggle').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('E1b 4×256 CS Sum');

    // Bridge & DCT/D4 submodes
    await page.getByTestId('tt209m-view-tab-bridge_dct').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('r = 256');
    await expect(tel).toContainText('2.88×');
    await page.getByTestId('tt209m-ctrl-sub-dct').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('cond(Phi) = 1.0');

    // MBE Rollback: Tiled vs zero_right_slot + T3 live mini rollback
    await page.getByTestId('tt209m-view-tab-mbe_rollback').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('7.629395e-6');
    await page.getByTestId('tt209m-ctrl-mbe-zero').click();
    await waitForTt209mSettled(page);
    await page.getByTestId('tt209m-ctrl-mbe-livesim').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('T3');

    // Bonus arm toggle hides & unhides bonus arms cleanly
    await page.getByTestId('tt209m-arm-btn-arm3_b32_mbe').click();
    await waitForTt209mSettled(page);
    await page.getByTestId('tt209m-ctrl-bonus-toggle').click();
    await waitForTt209mSettled(page);
    await expect(page.getByTestId('tt209m-arm-btn-arm3_b32_mbe')).toBeHidden();
    expect((await getTt209mDebug(page)).activeArmId).toBe('arm3_dilution');
    await page.getByTestId('tt209m-ctrl-bonus-toggle').click();
    await waitForTt209mSettled(page);
    await expect(page.getByTestId('tt209m-arm-btn-arm3_b32_mbe')).toBeVisible();

    // Samplers View 6: S2D2 Canary + Run T3 Mini Sampler
    await page.getByTestId('tt209m-view-tab-samplers').click();
    await waitForTt209mSettled(page);
    await expect(page.getByTestId('tt209m-sampler-card-s2d2_reject_only')).toContainText('CANARY');
    await page.getByTestId('tt209m-ctrl-smp-run-mini').click();
    await expect(page.getByTestId('tt209m-view-samplers')).toContainText('T3 LIVE MINI SAMPLER');

    // Scoreboard View 7: EXPLORATORY WSD + T1 0 B-diff
    await page.getByTestId('tt209m-view-tab-scoreboard').click();
    await waitForTt209mSettled(page);
    const sb = page.getByTestId('tt209m-view-scoreboard');
    await expect(sb).toContainText('EXPLORATORY');
    await expect(sb).toContainText('0 B');
    await expect(sb).toContainText('3.814697e-6');

    assertCleanUiStrings(await page.locator('body').textContent(), 'Scientific controls body');
    guards.assertClean();
  });

  test('4. Research Drawer (Inspect, Ledger TT1–TT20, Mini Sim T3) & 16-Beat Guided Tour Restoration', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/tt209m/`, { waitUntil: 'networkidle' });
    await waitForTt209mSettled(page);
    await expect
      .poll(async () => (await getTt209mDebug(page)).tracesLoaded, { timeout: 6000 })
      .toBe(true);

    // Closed by default
    await expect(page.getByTestId('tt209m-drawer')).toBeHidden();
    await page.getByTestId('tt209m-drawer-toggle').click();
    await expect(page.getByTestId('tt209m-drawer')).toBeVisible();
    await expect(page.getByTestId('tt209m-invariant-strip')).toContainText('PASS');

    // Ledger tab
    await page.getByTestId('tt209m-drawer-tab-ledger').click();
    await expect(page.getByTestId('tt209m-ledger-TT1')).toBeVisible();
    await expect(page.getByTestId('tt209m-ledger-TT20')).toBeVisible();

    // Mini Sim T3 tab
    await page.getByTestId('tt209m-drawer-tab-sim').click();
    await page.getByTestId('tt209m-mini-run-mbe').click();
    await expect(page.getByTestId('tt209m-mini-results')).toContainText('true');
    await page.getByTestId('tt209m-mini-fork').click();
    await expect(page.getByTestId('tt209m-mini-fork')).toContainText('2/3');

    await page.getByTestId('tt209m-drawer-close').click();
    await expect(page.getByTestId('tt209m-drawer')).toBeHidden();

    // Guided Tour: switch to bridge_dct + case_b first, start tour, step, then exit & verify restore
    await page.getByTestId('tt209m-view-tab-bridge_dct').click();
    await page.getByTestId('tt209m-arm-btn-case_b').click();
    await waitForTt209mSettled(page);

    await page.getByTestId('tt209m-tour-toggle').click();
    await expect(page.getByTestId('tt209m-tour-banner')).toBeVisible();
    expect((await getTt209mDebug(page)).tourActive).toBe(true);

    await page.getByTestId('tt209m-tour-next').click();
    await waitForTt209mSettled(page);
    expect((await getTt209mDebug(page)).tourBeatIndex).toBe(1);
    expect((await getTt209mDebug(page)).viewId).toBe('splicing');

    await page.getByTestId('tt209m-tour-exit').click();
    await waitForTt209mSettled(page);
    const restored = await getTt209mDebug(page);
    expect(restored.tourActive).toBe(false);
    expect(restored.viewId).toBe('bridge_dct');
    expect(restored.activeArmId).toBe('case_b');

    assertCleanUiStrings(await page.locator('body').textContent(), 'Drawer + Tour body');
    guards.assertClean();
  });

  test(`5. GitHub Pages ${PAGES_BASE_PATH}tt209m/ Subpath Boot, HTTP 200 Assets & Non-Blank WebGL2`, async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${PAGES_BASE_URL}tt209m/`, { waitUntil: 'networkidle' });
    await waitForTt209mSettled(page);
    await expect
      .poll(async () => (await getTt209mDebug(page)).tracesLoaded, { timeout: 6000 })
      .toBe(true);

    const canvas = getAppCanvasLocator(page, 'tt209m');
    await assertCanvasNonBlank(canvas, `Subpath ${PAGES_BASE_PATH}tt209m/ Macro`);
    expect(await getAppGlErrorCount(page, 'tt209m')).toBe(0);

    const jsAssets = guards.loadedJsAssets.filter((u) => u.includes(`${PAGES_BASE_PATH}assets/`));
    const cssAssets = guards.loadedCssAssets.filter((u) => u.includes(`${PAGES_BASE_PATH}assets/`));
    expect(jsAssets.length).toBeGreaterThanOrEqual(2);
    expect(cssAssets.length).toBeGreaterThan(0);

    assertCleanUiStrings(await page.locator('body').textContent(), 'Subpath /glassweights/tt209m/ body');
    guards.assertClean();
  });

  test('6. Responsive Containment & Visual Inspection Screenshots (1440×900, 1024×800, 390×844)', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);
    await page.goto(`${ROOT_BASE_URL}/tt209m/`, { waitUntil: 'networkidle' });
    await expect
      .poll(async () => (await getTt209mDebug(page)).tracesLoaded, { timeout: 6000 })
      .toBe(true);

    for (const vp of [
      { width: 1440, height: 900 },
      { width: 1024, height: 800 },
      { width: 390, height: 844 },
    ]) {
      await page.setViewportSize(vp);
      await waitForTt209mSettled(page);
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - window.innerWidth,
      );
      expect(overflow, `Overflow at ${vp.width}x${vp.height}`).toBeLessThanOrEqual(1);
    }

    await page.setViewportSize({ width: 1440, height: 900 });
    for (const v of ['macro', 'splicing', 'bridge_dct', 'mbe_rollback', 'scoreboard'] as const) {
      await page.getByTestId(`tt209m-view-tab-${v}`).click();
      await waitForTt209mSettled(page);
      await page.screenshot({ path: `test-results/tt209m-${v}-1440.png` });
    }

    guards.assertClean();
  });
});
