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

    // [H6] 'R' resets 3D camera without GL errors
    await page.keyboard.press('r');
    await waitForTt209mSettled(page);
    expect((await getTt209mDebug(page)).glErrorCount).toBe(0);

    // [M11] WEBGL_lose_context -> restoreContext recovers cleanly with 0 GL errors & non-blank canvas
    const lostRecovery = await page.evaluate(async () => {
      const c = document.querySelector<HTMLCanvasElement>('[data-testid="tt209m-webgl-canvas"]');
      const gl = c?.getContext('webgl2');
      const ext = gl?.getExtension('WEBGL_lose_context');
      if (!ext) return { skipped: true, fbShown: true, fbHidden: true };
      ext.loseContext();
      await new Promise((r) => setTimeout(r, 100));
      const fb = document.querySelector<HTMLElement>('[data-testid="tt209m-webgl-fallback"]');
      const fbShown = Boolean(fb && !fb.hidden);
      ext.restoreContext();
      await new Promise((r) => setTimeout(r, 200));
      const fbHidden = Boolean(fb && fb.hidden);
      return { skipped: false, fbShown, fbHidden };
    });
    await waitForTt209mSettled(page);
    expect(lostRecovery.fbShown).toBe(true);
    expect(lostRecovery.fbHidden).toBe(true);
    expect(await getAppGlErrorCount(page, 'tt209m')).toBe(0);
    await assertCanvasNonBlank(canvas, '3D View after WEBGL_lose_context recovery');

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

    // Splicing 26x sink check: Arm 3 (0.44%) vs Arm 1 (11.54%); E1b hidden until toggled [M5]
    await page.getByTestId('tt209m-view-tab-splicing').click();
    await waitForTt209mSettled(page);
    const tel = page.getByTestId('tt209m-telemetry-card');
    await expect(tel).toContainText('0.44%');
    await expect(tel).toContainText('11.54%');
    await expect(tel).not.toContainText('E1b 4×256');
    await page.getByTestId('tt209m-ctrl-e1b-toggle').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('E1b 4×256 CS Sum');

    // Bridge & DCT/D4 submodes + per-layer W_dil [H3] + 2.88x vs Arm 1 [H4]
    await page.getByTestId('tt209m-view-tab-bridge_dct').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('r = 256');
    await expect(tel).toContainText('2.88× vs Arm 1');
    await expect(tel).toContainText('0.0913 / off 0.0999');
    await page.getByTestId('tt209m-ctrl-layer').fill('0');
    await page.getByTestId('tt209m-ctrl-layer').dispatchEvent('input');
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('0.0899 / off 0.0914');
    await page.getByTestId('tt209m-ctrl-sub-dct').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('cond(Phi) = 1.0');

    // MBE Rollback: [H1] regression count, [H2] Case B non-inverted policy toggle, [M2] live mini sync
    await page.getByTestId('tt209m-view-tab-mbe_rollback').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('7.629395e-6');
    await expect(tel).toContainText('(12 regressions)');
    await expect(tel).not.toContainText('2,3,5');

    // Verify Case B MBE toggle is NOT inverted [H2]
    await page.getByTestId('tt209m-arm-btn-case_b').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('nope_17slot_collision');
    await expect(tel).toContainText('(0 regressions)');
    await page.getByTestId('tt209m-ctrl-mbe-zero').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('zero_right_slot_local_rope');
    await page.getByTestId('tt209m-arm-btn-arm3_dilution').click();
    await waitForTt209mSettled(page);
    await page.getByTestId('tt209m-ctrl-mbe-livesim').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('T3');

    // Verify right-click contextmenu is prevented on 3D canvas [M9]
    const ctxPrevented = await page.evaluate(() => {
      const c = document.querySelector<HTMLCanvasElement>('[data-testid="tt209m-webgl-canvas"]');
      if (!c) return false;
      const ev = new MouseEvent('contextmenu', { bubbles: true, cancelable: true, button: 2 });
      c.dispatchEvent(ev);
      return ev.defaultPrevented;
    });
    expect(ctxPrevented).toBe(true);

    // Bonus arm toggle hides & unhides bonus arms cleanly; arm3_b32_mbe disables zero_right_slot
    await page.getByTestId('tt209m-arm-btn-arm3_b32_mbe').click();
    await waitForTt209mSettled(page);
    await expect(page.getByTestId('tt209m-ctrl-mbe-zero')).toBeDisabled();
    await page.getByTestId('tt209m-ctrl-bonus-toggle').click();
    await waitForTt209mSettled(page);
    await expect(page.getByTestId('tt209m-arm-btn-arm3_b32_mbe')).toBeHidden();
    expect((await getTt209mDebug(page)).activeArmId).toBe('arm3_dilution');
    await page.getByTestId('tt209m-ctrl-bonus-toggle').click();
    await waitForTt209mSettled(page);
    await expect(page.getByTestId('tt209m-arm-btn-arm3_b32_mbe')).toBeVisible();

    // View 5 Repair: Item #100 shows single-pass logits and disables T=16 step slider
    await page.getByTestId('tt209m-view-tab-repair').click();
    await waitForTt209mSettled(page);
    await page.getByTestId('tt209m-ctrl-e3a-item1').click();
    await expect(page.getByTestId('tt209m-view-repair')).toContainText('Item #100');
    await expect(page.getByTestId('tt209m-view-repair')).toContainText('Single-Pass');
    await expect(page.getByTestId('tt209m-ctrl-e3a-step')).toBeDisabled();
    await page.getByTestId('tt209m-ctrl-e3a-item0').click();
    await expect(page.getByTestId('tt209m-ctrl-e3a-step')).toBeEnabled();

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

    // Closed by default; test keyboard 'I' toggle & non-overlap layout [H6][H7]
    await expect(page.getByTestId('tt209m-drawer')).toBeHidden();
    await page.keyboard.press('i');
    await expect(page.getByTestId('tt209m-drawer')).toBeVisible();
    await expect(page.getByTestId('tt209m-invariant-strip')).toContainText('PASS');

    // [H3] Layer scrub updates per-layer telemetry inside open drawer AND keeps keyboard focus on slider
    const telBeforeScrub = await page.getByTestId('tt209m-drawer-layer-telemetry').textContent();
    const layerSlider = page.getByTestId('tt209m-ctrl-layer');
    await layerSlider.focus();
    await page.keyboard.press('ArrowRight');
    await waitForTt209mSettled(page);
    const activeAfterArrow = await page.evaluate(() =>
      document.activeElement?.getAttribute('data-testid'),
    );
    expect(activeAfterArrow).toBe('tt209m-ctrl-layer');
    await layerSlider.fill('3');
    await layerSlider.dispatchEvent('input');
    await waitForTt209mSettled(page);
    const telAfterScrub = await page.getByTestId('tt209m-drawer-layer-telemetry').textContent();
    expect(telAfterScrub).not.toBe(telBeforeScrub);

    // [H7] The desktop inspector must leave both towers visible and fit the Gate 0 table.
    const layoutOverlap = await page.evaluate(() => {
      const dr = document.querySelector('[data-testid="tt209m-drawer"]')?.getBoundingClientRect();
      const canvas = document.querySelector('[data-testid="tt209m-webgl-canvas"]')?.getBoundingClientRect();
      const arm = document.querySelector('[data-testid="tt209m-armbar"]')?.getBoundingClientRect();
      const dock = document.querySelector('[data-testid="tt209m-control-dock"]')?.getBoundingClientRect();
      const wrap = document.querySelector('.tt209m-drawer .tt209m-table-wrap');
      const tbl = wrap?.querySelector('table');
      if (!dr || !canvas || !arm || !dock || !wrap || !tbl) {
        return { ok: false, gate0Unclipped: false, drTop: 0, armBottom: 0, drBottom: 0, dockTop: 0 };
      }
      return {
        ok: dr.top >= arm.bottom - 1 && dr.bottom <= dock.top + 1 && canvas.width > 0 && canvas.right <= dr.left,
        canvasRight: canvas.right,
        drLeft: dr.left,
        gate0Unclipped: tbl.scrollWidth <= wrap.clientWidth + 1,
        drTop: dr.top,
        armBottom: arm.bottom,
        drBottom: dr.bottom,
        dockTop: dock.top,
      };
    });
    expect(layoutOverlap.ok, `Drawer overlap detected: ${JSON.stringify(layoutOverlap)}`).toBe(true);
    expect(
      layoutOverlap.gate0Unclipped,
      `Desktop Gate 0 table clipped: ${JSON.stringify(layoutOverlap)}`,
    ).toBe(true);

    // Ledger tab: [M3] verify weight_geometry & engineering_guards filter chips exist and filter accurately
    await page.getByTestId('tt209m-drawer-tab-ledger').click();
    await expect(page.getByTestId('tt209m-ledger-TT1')).toBeVisible();
    await expect(page.getByTestId('tt209m-ledger-TT20')).toBeVisible();
    await page.locator('[data-ledger-filter="weight_geometry"]').click();
    await expect(page.getByTestId('tt209m-ledger-TT15')).toBeVisible();
    await page.locator('[data-ledger-filter="engineering_guards"]').click();
    await expect(page.getByTestId('tt209m-ledger-TT16')).toBeVisible();
    await expect(page.getByTestId('tt209m-ledger-TT17')).toBeVisible();
    await page.locator('[data-ledger-filter="all"]').click();

    // Mini Sim T3 tab: clicking drawer arm chip sticks across MBE button, while top Arm Bar switch recomputes digest cleanly [H8]
    await page.getByTestId('tt209m-drawer-tab-sim').click();
    await page.locator('[data-mini-arm="case_b"]').click();
    await expect(page.getByTestId('tt209m-mini-results')).toContainText('case_b');
    await page.getByTestId('tt209m-mini-run-mbe').click();
    await expect(page.getByTestId('tt209m-mini-results')).toContainText('case_b');

    const beforeMiniText = await page.getByTestId('tt209m-mini-results').textContent();
    await page.getByTestId('tt209m-arm-btn-arm1_rope').click();
    await page.getByTestId('tt209m-mini-run-mbe').click();
    const afterMiniText = await page.getByTestId('tt209m-mini-results').textContent();
    expect(afterMiniText).toContain('arm1_rope');
    expect(afterMiniText).toContain('true');
    expect(afterMiniText).not.toBe(beforeMiniText);
    await page.getByTestId('tt209m-mini-fork').click();
    await expect(page.getByTestId('tt209m-mini-fork')).toContainText('2/3');

    // Close drawer via Escape [H6]
    await page.keyboard.press('Escape');
    await expect(page.getByTestId('tt209m-drawer')).toBeHidden();

    // [H6] Number keys 1-7 switch views outside Tour
    await page.keyboard.press('3');
    await waitForTt209mSettled(page);
    expect((await getTt209mDebug(page)).viewId).toBe('bridge_dct');
    await page.getByTestId('tt209m-arm-btn-case_b').click();
    await waitForTt209mSettled(page);

    // [H6] 'T' starts Tour, ArrowRight/End/Home step beats, Esc closes drawer BEFORE exiting Tour on Beat 16
    await page.keyboard.press('t');
    await expect(page.getByTestId('tt209m-tour-banner')).toBeVisible();
    expect((await getTt209mDebug(page)).tourActive).toBe(true);

    await page.keyboard.press('ArrowRight');
    await waitForTt209mSettled(page);
    expect((await getTt209mDebug(page)).tourBeatIndex).toBe(1);
    expect((await getTt209mDebug(page)).viewId).toBe('splicing');
    // [H9] Beat 2 landmark must NEVER show literal 0.0x
    const beat2Overlay = await page.locator('.tt209m-overlay').textContent();
    expect(beat2Overlay).not.toContain('0.0×');
    expect(beat2Overlay).toContain('lower vs Primary');

    // Jump to Beat 16 (End key) where Drawer is open; first Esc closes Drawer while Tour stays active
    await page.keyboard.press('End');
    await waitForTt209mSettled(page);
    expect((await getTt209mDebug(page)).tourBeatIndex).toBe(15);
    await expect(page.getByTestId('tt209m-drawer')).toBeVisible();
    await page.keyboard.press('Escape');
    await waitForTt209mSettled(page);
    await expect(page.getByTestId('tt209m-drawer')).toBeHidden();
    expect((await getTt209mDebug(page)).tourActive).toBe(true);

    // Second Esc exits Tour and restores bridge_dct + case_b
    await page.keyboard.press('Escape');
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
    await page.emulateMedia({ reducedMotion: 'reduce' });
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

    // Compact portrait controls must drive the same session as the desktop bars.
    const viewPicker = page.getByTestId('tt209m-view-select');
    const armPicker = page.getByTestId('tt209m-arm-select');
    await expect(viewPicker).toHaveValue('macro');
    await expect(armPicker).toHaveValue('arm3_dilution');
    await viewPicker.selectOption('splicing');
    await armPicker.selectOption('case_b');
    await waitForTt209mSettled(page);
    expect(await getTt209mDebug(page)).toMatchObject({ viewId: 'splicing', activeArmId: 'case_b' });
    await armPicker.selectOption('arm3_dilution');
    await waitForTt209mSettled(page);
    // [#57] All three Splicing callouts remain visible and non-overlapping at 390x844
    const splicing390Labels = await page.evaluate(() => {
      const stage = document.querySelector('[data-testid="tt209m-3d-stage"]')!.getBoundingClientRect();
      const pills = [...document.querySelectorAll<HTMLElement>('.tt209m-landmark-pill')]
        .filter(el => !el.hidden && (el.textContent?.trim().length ?? 0) > 0)
        .map(el => ({ text: el.textContent!.trim(), r: el.getBoundingClientRect() }));
      let overlaps = 0;
      let outside = 0;
      for (let i = 0; i < pills.length; i++) {
        const a = pills[i]!.r;
        if (a.left < stage.left - 1 || a.right > stage.right + 1 || a.top < stage.top - 1 || a.bottom > stage.bottom + 1) {
          outside += 1;
        }
        for (let j = i + 1; j < pills.length; j++) {
          const b = pills[j]!.r;
          if (a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top) overlaps += 1;
        }
      }
      return { count: pills.length, overlaps, outside, texts: pills.map(p => p.text) };
    });
    expect(splicing390Labels.count).toBe(3);
    expect(splicing390Labels.overlaps).toBe(0);
    expect(splicing390Labels.outside).toBe(0);

    // Capture all 7 views at 1440x900
    await page.setViewportSize({ width: 1440, height: 900 });
    await expect(viewPicker).toBeHidden();
    await expect(page.getByTestId('tt209m-view-tab-splicing')).toHaveAttribute('aria-selected', 'true');
    await expect(page.getByTestId('tt209m-arm-btn-arm3_dilution')).toHaveAttribute('aria-pressed', 'true');
    for (const v of [
      'macro',
      'splicing',
      'bridge_dct',
      'mbe_rollback',
      'repair',
      'samplers',
      'scoreboard',
    ] as const) {
      await page.getByTestId(`tt209m-view-tab-${v}`).click();
      await waitForTt209mSettled(page);
      await page.screenshot({ path: `test-results/tt209m-${v}-1440.png` });
    }

    // Open Research Drawer screenshots + non-overlap checks at 1440x900 and 390x844
    await page.getByTestId('tt209m-view-tab-macro').click();
    await waitForTt209mSettled(page);
    await page.getByTestId('tt209m-drawer-toggle').click();
    await waitForTt209mSettled(page);
    await page.screenshot({ path: 'test-results/tt209m-drawer-1440.png' });

    await page.setViewportSize({ width: 390, height: 844 });
    await waitForTt209mSettled(page);
    const mobileDrawerOk = await page.evaluate(() => {
      const dr = document.querySelector('[data-testid="tt209m-drawer"]')?.getBoundingClientRect();
      const arm = document.querySelector('[data-testid="tt209m-armbar"]')?.getBoundingClientRect();
      const dock = document.querySelector('[data-testid="tt209m-control-dock"]')?.getBoundingClientRect();
      return Boolean(dr && arm && dock && dr.top >= arm.bottom - 1 && dr.bottom <= dock.top + 1);
    });
    expect(mobileDrawerOk, 'Mobile 390x844 drawer must not overlap armbar or dock').toBe(true);
    await page.screenshot({ path: 'test-results/tt209m-drawer-390.png' });
    await page.getByTestId('tt209m-drawer-close').click();

    // [M11] Mobile 390x844 Stats toggle opens & closes telemetry card cleanly
    await expect(page.getByTestId('tt209m-telemetry-card')).toBeHidden();
    await page.getByTestId('tt209m-mobile-tel-toggle').click();
    await expect(page.getByTestId('tt209m-telemetry-card')).toBeVisible();
    await page.getByTestId('tt209m-mobile-tel-toggle').click();
    await expect(page.getByTestId('tt209m-telemetry-card')).toBeHidden();

    // Tour Beats 2, 6, 9, 12, 14, and 16 screenshots at 1440x900
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.getByTestId('tt209m-tour-toggle').click();
    await waitForTt209mSettled(page);
    const targetBeats = new Set([2, 6, 9, 12, 14, 16]);
    for (let b = 1; b <= 16; b++) {
      if (targetBeats.has(b)) {
        await waitForTt209mSettled(page);
        await page.screenshot({ path: `test-results/tt209m-beat-${b}-1440.png` });
      }
      if (b < 16) {
        await page.getByTestId('tt209m-tour-next').click();
      }
    }
    // Verify 1024x800 Beat 16 Drawer + Tour Banner non-overlap simultaneously
    await page.setViewportSize({ width: 1024, height: 800 });
    await waitForTt209mSettled(page);
    const beat16At1024Ok = await page.evaluate(() => {
      const dr = document.querySelector('[data-testid="tt209m-drawer"]')?.getBoundingClientRect();
      const arm = document.querySelector('[data-testid="tt209m-armbar"]')?.getBoundingClientRect();
      const banner = document.querySelector('[data-testid="tt209m-tour-banner"]')?.getBoundingClientRect();
      const dock = document.querySelector('[data-testid="tt209m-control-dock"]')?.getBoundingClientRect();
      return Boolean(
        dr &&
          arm &&
          banner &&
          dock &&
          dr.top >= arm.bottom - 1 &&
          dr.bottom <= banner.top + 1 &&
          banner.bottom <= dock.top + 1,
      );
    });
    expect(beat16At1024Ok, '1024x800 Beat 16 drawer + tour banner must not overlap').toBe(true);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.getByTestId('tt209m-tour-exit').click();
    await waitForTt209mSettled(page);

    guards.assertClean();
  });
});

test('TT209M exact values are available by hover and keyboard with reduced motion', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto(`${ROOT_BASE_URL}/tt209m/`, { waitUntil: 'networkidle' });
  await waitForTt209mSettled(page);
  await page.getByTestId('tt209m-view-tab-repair').click();
  const bar = page.getByTestId('tt209m-e3a-margins-svg').locator('[data-metric]').first();
  await bar.hover();
  const tip = page.getByRole('tooltip');
  await expect(tip).toContainText('Bidirectional B · 0.555');
  await bar.focus();
  await page.keyboard.press('ArrowRight');
  await expect(tip).toContainText('Bidirectional B · 0.5225');
  await page.keyboard.press('Escape');
  await expect(tip).toBeHidden();
  await page.getByTestId('tt209m-view-tab-scoreboard').click();
  const curvesSvg = page.getByTestId('tt209m-training-curves-svg');
  await expect(curvesSvg).toContainText('500M');
  await expect(curvesSvg).toContainText('650M');
  const samples = curvesSvg.locator('[data-metric]');
  await expect(samples).toHaveCount(64);
  await samples.first().hover();
  await expect(tip).toContainText('13.851');
  await expect(tip).not.toContainText('7.016');
  await samples.nth(48).hover();
  await expect(tip).toContainText('500.07M');
  await expect(tip).toContainText('7.016');
  await expect(tip).not.toContainText('Case B');
});

test('Rollback keeps the same framing after a delayed trace or a tour from a chart', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  await page.route('**/assets/tracesLoader-*.js', async route => {
    await gate;
    await route.continue();
  });
  const openRollback = async () => {
    await page.getByTestId('tt209m-view-tab-mbe_rollback').click();
    await waitFrames(page, 3);
  };
  const projectedLabels = () => page.locator('.tt209m-landmark-pill:visible').evaluateAll(labels =>
    labels.map(el => {
      const { x, y } = el.getBoundingClientRect();
      return [Math.round(x), Math.round(y)];
    }),
  );
  try {
    await page.goto(`${ROOT_BASE_URL}/tt209m/`, { waitUntil: 'domcontentloaded' });
    await openRollback();
    expect((await getTt209mDebug(page)).tracesLoaded).toBe(false);
  } finally {
    release();
  }
  await expect.poll(async () => (await getTt209mDebug(page)).tracesLoaded).toBe(true);
  await waitForTt209mSettled(page);
  const late = await projectedLabels();
  await page.getByTestId('tt209m-view-tab-macro').click();
  await waitFrames(page, 3);
  await openRollback();
  const ready = await projectedLabels();
  expect(ready.length).toBeGreaterThan(1);
  expect(late).toEqual(ready);

  // A chart has no camera. Leaving its tour must not restore a stale macro pose.
  await page.getByTestId('tt209m-view-tab-macro').click();
  await waitFrames(page, 3);
  await page.getByTestId('tt209m-view-tab-repair').click();
  await page.getByTestId('tt209m-tour-toggle').click();
  await page.getByTestId('tt209m-tour-exit').click();
  await openRollback();
  expect(await projectedLabels()).toEqual(ready);
});

for (const base of [ROOT_BASE_URL + '/', PAGES_BASE_URL]) {
  test(`Replay failure, explicit single-flight retry and current selection · ${base}`, async ({ page }) => {
    let calls = 0;
    let release!: () => void;
    const pending = new Promise<void>(resolve => { release = resolve; });
    await page.route(/tracesLoader[^/]*\.js/, async route => {
      if (++calls === 1) return route.fulfill({ status: 503, body: 'offline' });
      await pending;
      await route.continue();
    });
    await page.goto(`${base}tt209m/`);
    const retry = page.getByTestId('tt209m-retry');
    await expect(retry).toBeVisible();
    await page.getByTestId('tt209m-view-tab-repair').click();
    await expect(page.getByTestId('tt209m-view-repair')).not.toContainText('T4 REPLAY');
    await page.getByTestId('tt209m-view-tab-samplers').click();
    await expect(page.getByTestId('tt209m-sampler-card-edlm_k8')).toContainText('Replay unavailable');
    await retry.evaluate(btn => { (btn as HTMLElement).click(); (btn as HTMLElement).click(); });
    await page.getByTestId('tt209m-arm-btn-case_b').click();
    release();
    await expect.poll(async () => (await getTt209mDebug(page)).tracesLoaded).toBe(true);
    expect((await getTt209mDebug(page)).activeArmId).toBe('case_b');
    await expect(page.getByTestId('tt209m-sampler-card-edlm_k8')).toContainText('Replay PASS');
    expect(calls).toBe(2);
  });
}

for (const base of [ROOT_BASE_URL + '/', PAGES_BASE_URL]) {
  test(`Tour keyboard, bonus requirements and isolated drawer edits · ${base}`, async ({ page }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.goto(`${base}tt209m/`);
    const id = (name: string) => page.getByTestId('tt209m-' + name);
    await id('drawer-toggle').click();
    await id('drawer-tab-ledger').click();
    const filter = page.locator('[data-ledger-filter="core_hypothesis"]');
    await filter.click();
    await id('tour-toggle').click();
    const next = id('tour-next');
    await next.focus();
    for (const key of ['Enter', 'Enter', 'Space']) {
      await page.keyboard.press(key);
      await expect(next).toBeFocused();
    }
    expect(await getTt209mDebug(page)).toMatchObject({ tourBeatIndex: 3, activeArmId: 'arm2_nope_option2c' });
    await expect(id('ctrl-bonus-toggle')).toBeDisabled();
    await id('tour-prev').click();
    await id('ctrl-bonus-toggle').click();
    for (let i = 2; i < 11; i++) await next.click();
    expect(await getTt209mDebug(page)).toMatchObject({ tourBeatIndex: 11, activeArmId: 'arm3_b32_mbe' });
    await page.keyboard.press('End');
    await id('drawer-tab-sim').focus();
    await page.keyboard.press('ArrowLeft');
    await expect(id('drawer-tab-ledger')).toBeFocused();
    await expect(id('drawer').locator('[role=tab][tabindex="0"]')).toHaveCount(1);
    await page.locator('[data-ledger-filter="ablation_2x2"]').click();
    await id('drawer-tab-sim').click();
    await id('mini-fork').click();
    expect((await getTt209mDebug(page)).tourBeatIndex).toBe(15);
    await page.keyboard.press('Escape');
    await expect(id('drawer')).toBeHidden();
    await page.keyboard.press('Escape');
    await expect(id('tour-toggle')).toBeFocused();
    await expect(filter).toHaveClass(/is-active/);
    await id('drawer-tab-sim').click();
    await expect(id('mini-fork')).toContainText('1/3');
  });
}

for (const base of [ROOT_BASE_URL + '/', PAGES_BASE_URL]) {
  test(`Short-stage picking, loss mid-gesture and one restored upload · ${base}`, async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 330 });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.goto(`${base}tt209m/`);
    await expect.poll(async () => (await getTt209mDebug(page)).tracesLoaded).toBe(true);
    await waitForTt209mSettled(page);
    const canvas = getAppCanvasLocator(page, 'tt209m');
    const stats = page.getByTestId('tt209m-mobile-tel-toggle');
    await expect(stats).toBeVisible({ timeout: 2500 });
    await stats.focus();
    await page.keyboard.press('Enter');
    const card = page.getByTestId('tt209m-telemetry-card');
    const stage = await canvas.boundingBox();
    expect((await card.boundingBox())!.y).toBeGreaterThanOrEqual(stage!.y);
    await card.focus();
    await page.keyboard.press('End');
    await expect.poll(() => card.evaluate(c => c.scrollHeight - c.scrollTop - c.clientHeight)).toBeLessThan(2);
    await stats.click();
    const pill = page.locator('.tt209m-hover-pill');
    await page.mouse.move(662, 155);
    await expect(pill).toContainText('L23');
    await expect(pill).toBeVisible();
    const first = await pill.textContent();
    await page.getByTestId('tt209m-arm-btn-arm1_rope').evaluate(b => (b as HTMLElement).click());
    await expect(pill).not.toHaveText(first!);
    await expect(pill).toBeVisible();
    await page.mouse.click(662, 155);
    expect((await getTt209mDebug(page)).selectedLayer).toBe(23);
    await page.mouse.down();
    await page.mouse.move(668, 160);
    const before = await getTt209mDebug(page);
    await canvas.evaluate(c => {
      const ext = (c as HTMLCanvasElement).getContext('webgl2')!.getExtension('WEBGL_lose_context')!;
      Object.assign(window, { restoreMini: () => ext.restoreContext() });
      ext.loseContext();
    });
    const fallback = page.getByTestId('tt209m-webgl-fallback');
    await expect(fallback).toBeVisible();
    await expect(pill).toBeHidden();
    expect(await canvas.evaluate(c => c.hasPointerCapture(1))).toBe(false);
    await page.mouse.up();
    await page.mouse.click(662, 155);
    expect((await getTt209mDebug(page)).selectedLayer).toBe(23);
    await page.getByTestId('tt209m-view-tab-repair').click();
    await expect(page.getByTestId('tt209m-view-repair')).toBeVisible();
    await page.evaluate(() => (window as typeof window & { restoreMini(): void }).restoreMini());
    await page.getByTestId('tt209m-view-tab-macro').click();
    await expect(fallback).toBeHidden();
    await waitForTt209mSettled(page);
    expect(await getTt209mDebug(page)).toMatchObject({ glErrorCount: 0, rafActive: false,
      atlasUploadCount: before.atlasUploadCount + 1 });
    await assertCanvasNonBlank(canvas, 'restored short-stage canvas');
  });
}

for (const base of [ROOT_BASE_URL + '/', PAGES_BASE_URL]) {
  test(`RG32F residency, payload hashes and effective arm · ${base}`, async ({ page }) => {
    await page.addInitScript(() => {
      const uploads: string[] = [];
      Object.assign(window, { miniUploads: uploads });
      const gl = WebGL2RenderingContext.prototype;
      gl.texImage2D = new Proxy(gl.texImage2D, {
        apply(target, context, args) {
          const data = args[8];
          if (args[2] === context.RG32F && data instanceof Float32Array) {
            let hash = 2166136261;
            for (const byte of new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
              hash = Math.imul(hash ^ byte, 16777619);
            uploads.push(`${data.byteLength}:${hash >>> 0}`);
          }
          return Reflect.apply(target, context, args);
        },
      });
    });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.goto(`${base}tt209m/`);
    await expect.poll(async () => (await getTt209mDebug(page)).tracesLoaded).toBe(true);
    const list = async () => {
      await waitForTt209mSettled(page);
      return page.evaluate(() => (window as typeof window & { miniUploads: string[] }).miniUploads);
    };
    const id = (name: string) => page.getByTestId('tt209m-' + name);
    await expect(id('ctrl-div-init')).toBeDisabled();
    // [#40] Shared frozen Tower A summary (4.19%) stays unchanged across Arm 3 and Case B
    await expect(id('telemetry-card')).toContainText('4.19%');
    await id('arm-btn-case_b').click();
    await expect(id('telemetry-card')).toContainText('4.19%');
    const ref = await list();
    await id('ctrl-div-init').click();
    const changed = await list();
    expect(changed).toHaveLength(ref.length + 1);
    expect(changed.at(-1)).not.toBe(ref.at(-1));
    // [#68] Splicing E1b companion visibility toggle must not re-upload identical RG32F bytes
    await id('view-tab-splicing').click();
    const splBase = await list();
    await id('ctrl-e1b-toggle').click();
    expect(await list()).toEqual(splBase);
    await expect(id('telemetry-card')).toContainText('E1b 4×256');
    await id('ctrl-e1b-toggle').click();
    expect(await list()).toEqual(splBase);
    await id('ctrl-cond-reordered').click();
    const splReord = await list();
    expect(splReord).toHaveLength(splBase.length + 1);
    expect(splReord.at(-1)).not.toBe(splBase.at(-1));
    await id('view-tab-mbe_rollback').click();
    const tiled = await list();
    for (const action of ['ctrl-rb-naive', 'ctrl-rb-exact', 'ctrl-mbe-livesim']) {
      await id(action).click();
      expect(await list()).toEqual(tiled);
    }
    await id('ctrl-mbe-zero').click();
    const zero = await list();
    expect(zero).toHaveLength(tiled.length + 1);
    expect(zero.at(-1)).not.toBe(tiled.at(-1));
    await id('view-tab-bridge_dct').click();
    const bridge = await list();
    await id('arm-btn-arm1_rope').click();
    expect(await list()).toEqual(bridge);
    await expect(id('telemetry-card')).toContainText('Case B');
  });
}

for (const base of [ROOT_BASE_URL + '/', PAGES_BASE_URL]) {
  test(`Coalesced orbit reversal and retained tour buffers · ${base}`, async ({ page }) => {
    const guards = attachRuntimeGuards(page);
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.goto(`${base}tt209m/`, { waitUntil: 'networkidle' });
    await waitForTt209mSettled(page);
    const landmarks = () => page.locator('.tt209m-landmark-pill:visible').evaluateAll(labels =>
      labels.map(el => {
        const { x, y } = el.getBoundingClientRect();
        return [Math.round(x), Math.round(y)];
      }),
    );
    const initial = await landmarks();
    expect(initial.length).toBeGreaterThan(1);
    // Two opposite samples in one frame. Dropping the second delta on
    // pick invalidation leaves a non-zero orbit.
    await getAppCanvasLocator(page, 'tt209m').evaluate(c => {
      for (const [type, x] of [
        ['pointerdown', 720], ['pointermove', 890], ['pointermove', 720], ['pointerup', 720],
      ] as const) {
        c.dispatchEvent(new PointerEvent(type, { pointerId: 205, clientX: x, clientY: 450, button: 0 }));
      }
    });
    await waitForTt209mSettled(page);
    expect(await landmarks()).toEqual(initial);
    // [#69] Startup on Macro with drawer closed allocates zero T3 mini logit buffers
    expect((await getTt209mDebug(page)).memoryTotalBytes).toBe(0);
    // First intentional entry into Mini Sim T3 materializes deterministic b0 (960 B)
    await page.getByTestId('tt209m-drawer-toggle').click();
    await page.getByTestId('tt209m-drawer-tab-sim').click();
    await expect(page.getByTestId('tt209m-mini-results')).toContainText('3a5b6a4d3e3c5b8e');
    await page.getByTestId('tt209m-drawer-close').click();
    await waitForTt209mSettled(page);
    const beforeTour = await landmarks();
    const { memoryTotalBytes } = await getTt209mDebug(page);
    expect(memoryTotalBytes).toBe(960);
    await page.getByTestId('tt209m-tour-toggle').click();
    expect((await getTt209mDebug(page)).memoryTotalBytes).toBe(2 * memoryTotalBytes);
    await page.getByTestId('tt209m-tour-exit').click();
    await waitForTt209mSettled(page);
    expect((await getTt209mDebug(page)).memoryTotalBytes).toBe(memoryTotalBytes);
    expect(await landmarks()).toEqual(beforeTour);
    // [#62] Live mini MBE rollback branch restores cleanly on immediate tour exit
    await page.getByTestId('tt209m-view-tab-mbe_rollback').click();
    await waitForTt209mSettled(page);
    await page.getByTestId('tt209m-ctrl-mbe-livesim').click();
    await waitForTt209mSettled(page);
    const tel = page.getByTestId('tt209m-telemetry-card');
    await expect(tel).toContainText('T3');
    await expect(tel).toContainText('1.192093e-7');
    await page.getByTestId('tt209m-tour-toggle').click();
    await page.getByTestId('tt209m-tour-exit').click();
    await waitForTt209mSettled(page);
    await expect(tel).toContainText('T3');
    await expect(tel).toContainText('1.192093e-7');
    guards.assertClean();
  });
}
