import { expect, test, type Locator, type Page } from '@playwright/test';
import { PAGES_BASE_PATH, PAGES_BASE_URL, ROOT_BASE_URL } from '../../playwright.config';
import type { UniSpatialDebugHandle, UniSpatialDebugSnapshot } from '../../src/uni/app/types';
import type { UniSpatialViewMode } from '../../src/uni/scene/types';
import {
  assertCanvasNonBlank,
  assertCleanUiStrings,
  attachRuntimeGuards,
  waitForAppSettled,
  waitFrames,
} from './helpers';

declare global {
  interface Window {
    __uniSpatialDebug?: UniSpatialDebugHandle;
    __testSliderRef?: HTMLInputElement | null;
    __testControlsSlotRef?: HTMLElement | null;
    __testFirstSliderRef?: HTMLInputElement | null;
  }
}

interface RectBox {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

const waitForUniSettled = (page: Page) => waitForAppSettled(page, 'uni');

async function getUniDebug(page: Page): Promise<UniSpatialDebugSnapshot> {
  const snapshot = await page.evaluate(() => {
    const d = window.__uniSpatialDebug;
    return d ? d.getSnapshot() : null;
  });
  expect(snapshot, 'window.__uniSpatialDebug must be populated').not.toBeNull();
  return snapshot!;
}

const assertRgbCanvasNonBlank = (canvas: Locator, label: string) =>
  assertCanvasNonBlank(canvas, label, {
    minWidth: 32,
    minHeight: 24,
    minBuckets: 3,
    minNonBgRatio: 0.01,
  });

function assertNoBoundingBoxOverlap(
  a: RectBox,
  b: RectBox,
  labelA: string,
  labelB: string,
  context: string,
): void {
  const separated =
    a.x + a.width <= b.x + 1 ||
    b.x + b.width <= a.x + 1 ||
    a.y + a.height <= b.y + 1 ||
    b.y + b.height <= a.y + 1;
  expect(
    separated,
    `${context}: "${labelA}" (${JSON.stringify(a)}) must not overlap "${labelB}" (${JSON.stringify(b)})`,
  ).toBe(true);
}

const ALL_UNI_VIEWS: readonly UniSpatialViewMode[] = [
  'macro',
  'visual_input',
  'joint_attn',
  'ball_tree',
  'refinement',
  'output_edit',
  'opd_readonly',
] as const;

test.describe('Nemotron-Labs-Diffusion-Uni · Full Chromium WebGL2 E2E Suite', () => {
  test('1. Boot /uni/ Cleanly in Chromium WebGL2 with Zero GL Errors & Idle-RAF Settled', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/uni/`, { waitUntil: 'networkidle' });
    await waitForUniSettled(page);

    await expect(page.getByTestId('uni-app')).toBeVisible();
    await expect(page.getByTestId('uni-app-shell')).toBeVisible();
    await expect(page.getByTestId('uni-viewport-host')).toBeVisible();
    const canvas = page.getByTestId('uni-webgl-canvas');
    await expect(canvas).toBeVisible();
    await expect(page.getByTestId('uni-webgl-fallback')).toBeHidden();

    await assertCanvasNonBlank(canvas, 'Root /uni/ Macro initial frame');

    const initDbg = await getUniDebug(page);
    expect(initDbg.glErrorCount).toBe(0);
    expect(initDbg.viewMode).toBe('macro');
    expect(initDbg.rafActive).toBe(false);
    expect(initDbg.tourBeatCount).toBe(28);
    expect(initDbg.overlayCellNumNodes).toBeLessThanOrEqual(64);
    expect(initDbg.memoryAudit.withinBudget).toBe(true);

    // Strict idle-RAF sleep across a 250ms rest window
    await page.waitForTimeout(250);
    const idleDbg = await getUniDebug(page);
    expect(idleDbg.rafActive).toBe(false);
    expect(idleDbg.glErrorCount).toBe(0);

    assertCleanUiStrings(await page.locator('body').textContent(), 'Root /uni/ initial body');

    expect(guards.loadedJsAssets.length).toBeGreaterThan(0);
    expect(guards.loadedCssAssets.length).toBeGreaterThan(0);
    guards.assertClean();
  });

  test('2. All 7 Spatial Views + RG32F Atlas Upload Deduplication', async ({ page }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/uni/`, { waitUntil: 'networkidle' });
    await waitForUniSettled(page);

    const canvas = page.getByTestId('uni-webgl-canvas');

    for (const view of ALL_UNI_VIEWS) {
      await page.getByTestId(`uni-view-tab-${view}`).click();
      await waitForUniSettled(page);

      const dbg = await getUniDebug(page);
      expect(dbg.viewMode).toBe(view);
      expect(dbg.glErrorCount).toBe(0);
      expect(dbg.overlayCellNumNodes).toBeLessThanOrEqual(64);
      expect(dbg.rafActive).toBe(false);

      await assertCanvasNonBlank(canvas, `View ${view}`);
      assertCleanUiStrings(
        await page.locator('.uni-stage-title-card').textContent(),
        `Stage title card on ${view}`,
      );
      assertCleanUiStrings(
        await page.getByTestId('uni-inspector-body').textContent(),
        `Inspector body on ${view}`,
      );
    }

    // Verify RG32F atlas upload deduplication on View 3 (`joint_attn`)
    await page.getByTestId('uni-view-tab-joint_attn').click();
    await waitForUniSettled(page);

    const beforeHover = await getUniDebug(page);
    expect(beforeHover.atlasKey).not.toBeNull();
    expect(beforeHover.atlasUploadCount).toBeGreaterThan(0);

    const box = await canvas.boundingBox();
    expect(box, 'WebGL2 canvas must have a valid bounding box').not.toBeNull();
    const cx = box!.x + box!.width * 0.5;
    const cy = box!.y + box!.height * 0.5;

    // Hover and orbit-drag over the canvas — must NOT re-upload the RG32F atlas
    await page.mouse.move(cx - 40, cy - 20);
    await waitFrames(page, 2);
    await page.mouse.move(cx + 40, cy + 20);
    await waitFrames(page, 2);
    await page.mouse.down();
    await page.mouse.move(cx + 90, cy - 10, { steps: 5 });
    await page.mouse.up();
    await waitForUniSettled(page);

    const afterOrbit = await getUniDebug(page);
    expect(afterOrbit.atlasKey).toBe(beforeHover.atlasKey);
    expect(afterOrbit.atlasUploadCount).toBe(beforeHover.atlasUploadCount);
    expect(afterOrbit.glErrorCount).toBe(0);

    // Re-triggering identical view/atlasKey without changing data must NOT increment atlasUploadCount
    await page.getByTestId('uni-view-tab-joint_attn').click();
    await waitForUniSettled(page);

    const afterReclick = await getUniDebug(page);
    expect(afterReclick.atlasKey).toBe(beforeHover.atlasKey);
    expect(afterReclick.atlasUploadCount).toBe(beforeHover.atlasUploadCount);

    // Visiting View 1 (`macro`, atlasKey === null) and returning to identical `joint_attn` atlasKey
    await page.getByTestId('uni-view-tab-macro').click();
    await waitForUniSettled(page);
    expect((await getUniDebug(page)).atlasUploadCount).toBe(beforeHover.atlasUploadCount);

    await page.getByTestId('uni-view-tab-joint_attn').click();
    await waitForUniSettled(page);
    const afterRoundTrip = await getUniDebug(page);
    expect(afterRoundTrip.atlasKey).toBe(beforeHover.atlasKey);
    expect(afterRoundTrip.atlasUploadCount).toBe(beforeHover.atlasUploadCount);
    expect(afterRoundTrip.glErrorCount).toBe(0);

    guards.assertClean();
  });

  test('3. Live D5 Prefill Toggle (hf_faithful vs elastic_pruned) in Views 1 & 3', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/uni/`, { waitUntil: 'networkidle' });
    await waitForUniSettled(page);

    const canvas = page.getByTestId('uni-webgl-canvas');
    const dockHf = page.getByTestId('uni-dock-prefill-hf_faithful');
    const dockPruned = page.getByTestId('uni-dock-prefill-elastic_pruned');
    const inspHf = page.getByTestId('uni-inspector-d5-hf');
    const inspPruned = page.getByTestId('uni-inspector-d5-pruned');

    // View 1 (Macro): dock toggle & inspector toggle
    expect((await getUniDebug(page)).prefillMode).toBe('elastic_pruned');

    await dockHf.click();
    await waitForUniSettled(page);
    let dbg = await getUniDebug(page);
    expect(dbg.viewMode).toBe('macro');
    expect(dbg.prefillMode).toBe('hf_faithful');
    expect(dbg.glErrorCount).toBe(0);
    await expect(dockHf).toHaveAttribute('aria-pressed', 'true');
    await expect(inspHf).toHaveClass(/is-active/);
    await assertCanvasNonBlank(canvas, 'View 1 Macro HF-Faithful');

    await dockPruned.click();
    await waitForUniSettled(page);
    dbg = await getUniDebug(page);
    expect(dbg.prefillMode).toBe('elastic_pruned');
    expect(dbg.glErrorCount).toBe(0);
    await expect(dockPruned).toHaveAttribute('aria-pressed', 'true');
    await expect(inspPruned).toHaveClass(/is-active/);

    await inspHf.click();
    await waitForUniSettled(page);
    dbg = await getUniDebug(page);
    expect(dbg.prefillMode).toBe('hf_faithful');
    expect(dbg.glErrorCount).toBe(0);

    await inspPruned.click();
    await waitForUniSettled(page);
    dbg = await getUniDebug(page);
    expect(dbg.prefillMode).toBe('elastic_pruned');
    expect(dbg.glErrorCount).toBe(0);

    // View 3 (Joint / Split Attention): dock toggle & inspector toggle
    await page.getByTestId('uni-view-tab-joint_attn').click();
    await waitForUniSettled(page);

    await dockHf.click();
    await waitForUniSettled(page);
    dbg = await getUniDebug(page);
    expect(dbg.viewMode).toBe('joint_attn');
    expect(dbg.prefillMode).toBe('hf_faithful');
    expect(dbg.glErrorCount).toBe(0);
    await expect(dockHf).toHaveAttribute('aria-pressed', 'true');
    await assertCanvasNonBlank(canvas, 'View 3 Joint Attn HF-Faithful');

    await inspPruned.click();
    await waitForUniSettled(page);
    dbg = await getUniDebug(page);
    expect(dbg.prefillMode).toBe('elastic_pruned');
    expect(dbg.glErrorCount).toBe(0);
    await expect(dockPruned).toHaveAttribute('aria-pressed', 'true');
    await assertCanvasNonBlank(canvas, 'View 3 Joint Attn Elastic-Pruned');

    await inspHf.click();
    await waitForUniSettled(page);
    dbg = await getUniDebug(page);
    expect(dbg.prefillMode).toBe('hf_faithful');
    expect(dbg.glErrorCount).toBe(0);

    guards.assertClean();
  });

  test('4. View 4 U26 D = 17 Mismatch Panel & View 7 READ-ONLY · NO GRADIENTS Banner', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/uni/`, { waitUntil: 'networkidle' });
    await waitForUniSettled(page);

    // View 4: Ball-Tree Geometry & U26 D = 17 Floor-Rounding Mismatch Panel
    await page.getByTestId('uni-view-tab-ball_tree').click();
    await waitForUniSettled(page);

    const u26Panel = page.getByTestId('uni-u26-mismatch-panel');
    await expect(u26Panel).toBeVisible();
    await expect(u26Panel).toContainText('U26');
    await expect(u26Panel).toContainText('D=17');
    await expect(page.getByTestId('uni-opd-readonly-banner')).toBeHidden();
    assertCleanUiStrings(await u26Panel.textContent(), 'View 4 U26 Mismatch Panel');

    // View 7: Read-Only OPD Explorer Banner & Diagnostics Panel
    await page.getByTestId('uni-view-tab-opd_readonly').click();
    await waitForUniSettled(page);

    const opdBanner = page.getByTestId('uni-opd-readonly-banner');
    await expect(opdBanner).toBeVisible();
    await expect(opdBanner).toContainText('READ-ONLY · NO GRADIENTS');

    const opdPanel = page.getByTestId('uni-opd-diagnostics-panel');
    await expect(opdPanel).toBeVisible();
    await expect(opdPanel).toContainText('Gradients');
    await expect(opdPanel).toContainText('false');
    assertCleanUiStrings(await opdPanel.textContent(), 'View 7 OPD Diagnostics Panel');

    const dbg = await getUniDebug(page);
    expect(dbg.viewMode).toBe('opd_readonly');
    expect(dbg.glErrorCount).toBe(0);

    guards.assertClean();
  });

  test('5. 2D RGB Canvas Pixel Insets on Views 2, 5 & 6 + U18 Lock & <LOC_*> Grounding Pills', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/uni/`, { waitUntil: 'networkidle' });
    await waitForUniSettled(page);

    const pixelStrip = page.getByTestId('uni-pixel-strip');
    const pixelCanvases = pixelStrip.locator('canvas[data-testid^="uni-pixel-canvas-"]');

    // Views 2, 5, and 6 under default T2I task: non-blank 2D RGB <canvas> insets
    for (const view of ['visual_input', 'refinement', 'output_edit'] as const) {
      await page.getByTestId(`uni-view-tab-${view}`).click();
      await waitForUniSettled(page);

      await expect(pixelStrip).toBeVisible();
      const count = await pixelCanvases.count();
      expect(count, `Expected >= 1 RGB inset canvas on view ${view}`).toBeGreaterThanOrEqual(1);
      for (let i = 0; i < count; i++) {
        await assertRgbCanvasNonBlank(pixelCanvases.nth(i), `View ${view} RGB inset #${i}`);
      }
      expect((await getUniDebug(page)).glErrorCount).toBe(0);
    }

    // Activate `image_edit` task -> verify U18 lock pill on Views 2 and 6
    await page.getByTestId('uni-dock-task-image_edit').click();
    await waitForUniSettled(page);
    expect((await getUniDebug(page)).taskMode).toBe('image_edit');

    const lockPills = pixelStrip.locator('[data-testid^="uni-pixel-lock-pill-"]');
    expect(await lockPills.count(), 'Expected U18 lock pill(s) on View 6 in image_edit').toBeGreaterThanOrEqual(1);
    await expect(lockPills.first()).toBeVisible();
    await expect(lockPills.first()).toContainText('U18 Lock');
    await assertRgbCanvasNonBlank(pixelCanvases.first(), 'View 6 image_edit RGB inset');

    await page.getByTestId('uni-view-tab-visual_input').click();
    await waitForUniSettled(page);
    expect(await lockPills.count(), 'Expected U18 lock pill(s) on View 2 in image_edit').toBeGreaterThanOrEqual(1);
    await expect(lockPills.first()).toBeVisible();
    await expect(lockPills.first()).toContainText('U18 Lock');
    await assertRgbCanvasNonBlank(pixelCanvases.first(), 'View 2 image_edit RGB inset');

    // Activate `object_grounding` task -> verify <LOC_*> grounding pill on View 6
    await page.getByTestId('uni-dock-task-grounding').click();
    await waitForUniSettled(page);
    expect((await getUniDebug(page)).taskMode).toBe('object_grounding');

    await page.getByTestId('uni-view-tab-output_edit').click();
    await waitForUniSettled(page);

    const locPills = pixelStrip.locator('[data-testid^="uni-pixel-loc-pill-"]');
    expect(
      await locPills.count(),
      'Expected <LOC_*> grounding pill(s) on View 6 in object_grounding',
    ).toBeGreaterThanOrEqual(1);
    await expect(locPills.first()).toBeVisible();
    await expect(locPills.first()).toContainText('<LOC_');
    await assertRgbCanvasNonBlank(pixelCanvases.first(), 'View 6 object_grounding RGB inset');

    expect((await getUniDebug(page)).glErrorCount).toBe(0);
    guards.assertClean();
  });

  test('6. UNI6b Interactive Regressions: In-Place Slider DOM Identity & Hover Controls-Slot Preservation', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/uni/`, { waitUntil: 'networkidle' });
    await waitForUniSettled(page);

    // 1. View 3 (`joint_attn`): `uni-layer-slider` preserves exact DOM node & focus on 17 -> 18 input
    await page.getByTestId('uni-view-tab-joint_attn').click();
    await waitForUniSettled(page);

    const layerSlider = page.getByTestId('uni-layer-slider');
    await expect(layerSlider).toBeVisible();
    await layerSlider.focus();

    await page.evaluate(() => {
      const el = document.querySelector<HTMLInputElement>('[data-testid="uni-layer-slider"]');
      window.__testSliderRef = el;
      if (!el) throw new Error('Missing uni-layer-slider');
      el.value = '17';
      el.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await waitFrames(page, 2);

    await page.evaluate(() => {
      const el = window.__testSliderRef;
      if (!el) throw new Error('Missing saved layer slider reference');
      el.value = '18';
      el.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await waitForUniSettled(page);

    const layerSliderCheck = await page.evaluate(() => {
      const ref = window.__testSliderRef;
      const current = document.querySelector<HTMLInputElement>('[data-testid="uni-layer-slider"]');
      return {
        hasRef: Boolean(ref),
        isConnected: Boolean(ref?.isConnected),
        isActiveElement: ref !== null && ref === document.activeElement,
        sameDomNode: ref !== null && ref === current,
        value: ref?.value ?? null,
      };
    });
    expect(layerSliderCheck).toEqual({
      hasRef: true,
      isConnected: true,
      isActiveElement: true,
      sameDomNode: true,
      value: '18',
    });

    // 2. View 4 (`ball_tree`): `uni-code-slider` preserves exact DOM node & focus on input
    await page.getByTestId('uni-view-tab-ball_tree').click();
    await waitForUniSettled(page);

    const codeSlider = page.getByTestId('uni-code-slider');
    await expect(codeSlider).toBeVisible();
    await codeSlider.focus();

    await page.evaluate(() => {
      const el = document.querySelector<HTMLInputElement>('[data-testid="uni-code-slider"]');
      window.__testSliderRef = el;
      if (!el) throw new Error('Missing uni-code-slider');
      el.value = '99';
      el.dispatchEvent(new Event('input', { bubbles: true }));
    });
    await waitForUniSettled(page);

    const codeSliderCheck = await page.evaluate(() => {
      const ref = window.__testSliderRef;
      const current = document.querySelector<HTMLInputElement>('[data-testid="uni-code-slider"]');
      return {
        hasRef: Boolean(ref),
        isConnected: Boolean(ref?.isConnected),
        isActiveElement: ref !== null && ref === document.activeElement,
        sameDomNode: ref !== null && ref === current,
        value: ref?.value ?? null,
      };
    });
    expect(codeSliderCheck).toEqual({
      hasRef: true,
      isConnected: true,
      isActiveElement: true,
      sameDomNode: true,
      value: '99',
    });

    // 3. Hovering across `[data-testid="uni-webgl-canvas"]` NEVER replaces controls slot or its slider
    await page.evaluate(() => {
      const controlsSlot = document.querySelector<HTMLElement>(
        '[data-testid="uni-inspector-controls-slot"]',
      );
      const firstSlider = controlsSlot?.querySelector<HTMLInputElement>('input[type="range"]') ?? null;
      window.__testControlsSlotRef = controlsSlot;
      window.__testFirstSliderRef = firstSlider;
    });

    const cellSlot = page.getByTestId('uni-inspector-cell-slot');
    await expect(cellSlot).toBeVisible();

    const canvas = page.getByTestId('uni-webgl-canvas');
    const canvasBox = await canvas.boundingBox();
    expect(canvasBox).not.toBeNull();
    const probeCoords = [
      [0.25, 0.35],
      [0.5, 0.45],
      [0.65, 0.55],
      [0.4, 0.65],
      [0.55, 0.35],
    ] as const;

    for (const [fx, fy] of probeCoords) {
      await page.mouse.move(canvasBox!.x + canvasBox!.width * fx, canvasBox!.y + canvasBox!.height * fy);
      await waitFrames(page, 2);
    }
    await waitForUniSettled(page);

    await expect(cellSlot).toBeVisible();
    const hoverPreserveCheck = await page.evaluate(() => {
      const curSlot = document.querySelector<HTMLElement>(
        '[data-testid="uni-inspector-controls-slot"]',
      );
      const curSlider = curSlot?.querySelector<HTMLInputElement>('input[type="range"]') ?? null;
      const curCellSlot = document.querySelector<HTMLElement>(
        '[data-testid="uni-inspector-cell-slot"]',
      );
      return {
        controlsSlotPreserved:
          window.__testControlsSlotRef !== null && curSlot === window.__testControlsSlotRef,
        firstSliderPreserved:
          window.__testFirstSliderRef !== null &&
          curSlider === window.__testFirstSliderRef &&
          Boolean(curSlider?.isConnected),
        cellSlotMounted: Boolean(curCellSlot?.isConnected),
      };
    });
    expect(hoverPreserveCheck).toEqual({
      controlsSlotPreserved: true,
      firstSliderPreserved: true,
      cellSlotMounted: true,
    });

    expect((await getUniDebug(page)).glErrorCount).toBe(0);
    guards.assertClean();
  });

  test('7. 28-Beat Guided Tour + 1280×800 Zero-Overlap Layout + Escape Deferral + Free-Explore Restoration', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.setViewportSize({ width: 1280, height: 800 });
    await page.goto(`${ROOT_BASE_URL}/uni/`, { waitUntil: 'networkidle' });
    await waitForUniSettled(page);

    // Ensure inspector drawer is open at 1280x800
    const drawer = page.getByTestId('uni-inspector-drawer');
    await expect(drawer).toBeVisible();
    await expect(drawer).not.toHaveClass(/is-collapsed/);

    // Establish distinct Free-Explore state before launching tour
    await page.getByTestId('uni-view-tab-joint_attn').click();
    await waitForUniSettled(page);
    await page.getByTestId('uni-dock-step-back').click();
    await waitForUniSettled(page);

    const preTour = await getUniDebug(page);
    expect(preTour.viewMode).toBe('joint_attn');
    expect(preTour.activeRecordId).not.toBeNull();
    expect(preTour.tourActive).toBe(false);

    // Launch 28-beat Guided Tour
    await page.getByTestId('uni-tour-launch-btn').click();
    await waitForUniSettled(page);

    const tourHud = page.getByTestId('uni-tour-hud');
    await expect(tourHud).toBeVisible();
    let dbg = await getUniDebug(page);
    expect(dbg.tourActive).toBe(true);
    expect(dbg.tourBeatIndex).toBe(0);
    expect(dbg.tourBeatCount).toBe(28);

    // Verify Next / Prev controls work cleanly
    await page.getByTestId('uni-tour-next-btn').click();
    await waitForUniSettled(page);
    expect((await getUniDebug(page)).tourBeatIndex).toBe(1);
    await page.getByTestId('uni-tour-prev-btn').click();
    await waitForUniSettled(page);
    expect((await getUniDebug(page)).tourBeatIndex).toBe(0);

    // Representative beats across all 5 Acts
    const representativeBeats = [
      { idx: 0, expectedView: 'macro' as const, label: 'Beat 1 (Act 1 · Macro)' },
      { idx: 5, expectedView: 'visual_input' as const, label: 'Beat 6 (Act 2 · Visual Input)' },
      { idx: 11, expectedView: 'joint_attn' as const, label: 'Beat 12 (Act 3 · L17 Joint)' },
      { idx: 18, expectedView: 'ball_tree' as const, label: 'Beat 19 (Act 4 · U26 D=17)' },
      { idx: 19, expectedView: 'refinement' as const, label: 'Beat 20 (Act 4 · 4×6 VQ Canvas)' },
      { idx: 21, expectedView: 'output_edit' as const, label: 'Beat 22 (Act 4 · Dual-CFG Edit)' },
      { idx: 24, expectedView: 'output_edit' as const, label: 'Beat 25 (Act 5 · <LOC> Grounding)' },
      { idx: 25, expectedView: 'opd_readonly' as const, label: 'Beat 26 (Act 5 · OPD Read-Only)' },
    ] as const;

    const titleCard = page.locator('.uni-stage-title-card');
    const pixelStrip = page.getByTestId('uni-pixel-strip');
    const opdBanner = page.getByTestId('uni-opd-readonly-banner');

    for (const beat of representativeBeats) {
      if (beat.idx !== 0) {
        await page.evaluate((idx) => {
          window.__uniSpatialDebug?.goToBeat(idx);
        }, beat.idx);
        await waitForUniSettled(page);
      }

      const beatDbg = await getUniDebug(page);
      expect(beatDbg.tourActive).toBe(true);
      expect(beatDbg.tourBeatIndex).toBe(beat.idx);
      expect(beatDbg.viewMode).toBe(beat.expectedView);
      expect(beatDbg.glErrorCount).toBe(0);
      assertCleanUiStrings(await tourHud.textContent(), beat.label);

      // Strict zero bounding-box overlap check across visible HUD elements at 1280×800
      const hudBox = await tourHud.boundingBox();
      const titleBox = await titleCard.boundingBox();
      expect(hudBox, `${beat.label}: tourHud boundingBox`).not.toBeNull();
      expect(titleBox, `${beat.label}: stageTitleCard boundingBox`).not.toBeNull();

      const activeBoxes: { readonly label: string; readonly box: RectBox }[] = [
        { label: 'uni-tour-hud', box: hudBox! },
        { label: '.uni-stage-title-card', box: titleBox! },
      ];

      if (await pixelStrip.isVisible()) {
        const stripBox = await pixelStrip.boundingBox();
        if (stripBox && stripBox.width > 0 && stripBox.height > 0) {
          activeBoxes.push({ label: 'uni-pixel-strip', box: stripBox });
        }
      }

      if (await opdBanner.isVisible()) {
        const bannerBox = await opdBanner.boundingBox();
        if (bannerBox && bannerBox.width > 0 && bannerBox.height > 0) {
          activeBoxes.push({ label: 'uni-opd-readonly-banner', box: bannerBox });
        }
      }

      for (let i = 0; i < activeBoxes.length; i++) {
        for (let j = i + 1; j < activeBoxes.length; j++) {
          assertNoBoundingBoxOverlap(
            activeBoxes[i].box,
            activeBoxes[j].box,
            activeBoxes[i].label,
            activeBoxes[j].label,
            `${beat.label} @ 1280×800`,
          );
        }
      }

      // Check dock + inspector lock on Beat 19 (View 4, which has sliders, buttons, and checkbox)
      if (beat.idx === 18) {
        for (const dockTestId of [
          'uni-dock-step-back',
          'uni-dock-step-forward',
          'uni-dock-scrubber',
          'uni-dock-play-pause',
          'uni-dock-prefill-hf_faithful',
          'uni-dock-prefill-elastic_pruned',
          'uni-dock-execute-step',
        ] as const) {
          await expect(
            page.getByTestId(dockTestId),
            `${dockTestId} must be disabled during tour`,
          ).toBeDisabled();
        }

        await expect(page.getByTestId('uni-tour-lock-note')).toBeVisible();
        const unlockedControls = await page
          .getByTestId('uni-inspector-controls-slot')
          .locator('button:not([disabled]), input:not([disabled]), select:not([disabled])')
          .count();
        expect(
          unlockedControls,
          'All inspector view controls must be disabled during tour',
        ).toBe(0);
      }
    }

    // Click a `.uni-tour-ref-chip` -> switches inspector to Ledger tab and populates search
    const firstRefChip = tourHud.locator('.uni-tour-ref-chip').first();
    await expect(firstRefChip).toBeVisible();
    await firstRefChip.click();

    await expect(page.getByTestId('uni-inspector-tab-ledger')).toHaveAttribute(
      'aria-selected',
      'true',
    );
    const ledgerSearch = page.getByTestId('uni-ledger-search');
    await expect(ledgerSearch).toBeVisible();
    expect((await ledgerSearch.inputValue()).length).toBeGreaterThan(0);

    // Focus search input, type U26, press Escape -> must DEFER (tour stays active!)
    await ledgerSearch.focus();
    await ledgerSearch.fill('U26');
    await expect(ledgerSearch).toBeFocused();
    await expect(page.getByTestId('uni-ledger-card-U26')).toBeVisible();

    await page.keyboard.press('Escape');
    await waitFrames(page, 2);
    dbg = await getUniDebug(page);
    expect(dbg.tourActive, 'Escape inside ledger search input must NOT exit tour').toBe(true);
    await expect(tourHud).toBeVisible();

    // Blur search input and press Escape -> exits tour and restores Free-Explore state untouched
    await ledgerSearch.evaluate((el) => {
      (el as HTMLElement).blur();
    });
    await page.keyboard.press('Escape');
    await waitForUniSettled(page);

    await expect(tourHud).toBeHidden();
    const restored = await getUniDebug(page);
    expect(restored.tourActive).toBe(false);
    expect(restored.viewMode).toBe(preTour.viewMode);
    expect(restored.activeRecordId).toBe(preTour.activeRecordId);
    expect(restored.glErrorCount).toBe(0);

    guards.assertClean();
  });

  test(`8. GitHub Pages Subpath ${PAGES_BASE_PATH}uni/ Parity (HTTP 200 Assets, WebGL2 Render & Base-Path Switcher Links)`, async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);
    const uniCanvas = page.getByTestId('uni-webgl-canvas');

    await page.goto(`${PAGES_BASE_URL}uni/`, { waitUntil: 'networkidle' });
    await waitForUniSettled(page);

    const subpathJs = guards.loadedJsAssets.filter((u) => u.includes(`${PAGES_BASE_PATH}assets/`));
    const subpathCss = guards.loadedCssAssets.filter((u) => u.includes(`${PAGES_BASE_PATH}assets/`));
    expect(subpathJs.length, `Expected ${PAGES_BASE_PATH}assets/*.js HTTP 200`).toBeGreaterThan(0);
    expect(subpathCss.length, `Expected ${PAGES_BASE_PATH}assets/*.css HTTP 200`).toBeGreaterThan(0);

    await assertCanvasNonBlank(uniCanvas, `Subpath ${PAGES_BASE_PATH}uni/ Macro`);
    expect((await getUniDebug(page)).glErrorCount).toBe(0);

    await expect(page.getByTestId('nav-to-nano')).toHaveAttribute('href', PAGES_BASE_PATH);
    await expect(page.getByTestId('nav-to-twotower')).toHaveAttribute(
      'href',
      `${PAGES_BASE_PATH}twotower/`,
    );
    await expect(page.getByTestId('nav-to-diffusion')).toHaveAttribute(
      'href',
      `${PAGES_BASE_PATH}diffusion/`,
    );
    await expect(page.getByTestId('nav-to-uni')).toHaveAttribute('aria-current', 'page');

    // Interactive view switch + D5 prefill toggle under GitHub Pages subpath
    await page.getByTestId('uni-view-tab-joint_attn').click();
    await waitForUniSettled(page);
    await assertCanvasNonBlank(uniCanvas, `Subpath ${PAGES_BASE_PATH}uni/ Joint Attn`);
    await page.getByTestId('uni-dock-prefill-hf_faithful').click();
    await waitForUniSettled(page);
    expect((await getUniDebug(page)).prefillMode).toBe('hf_faithful');
    expect((await getUniDebug(page)).glErrorCount).toBe(0);

    guards.assertClean();
  });
});

// Real CSS coordinates; the debug projection supplies a target, never the hit result.
for (const dpr of [1, 2]) {
  test.describe(`Uni client geometry DPR ${dpr}`, () => {
    test.use({deviceScaleFactor: dpr, reducedMotion: dpr === 1 ? 'no-preference' : 'reduce'});
    test('Root and Pages: CSS, SVG, WebGL and layer/head pointer identity', async ({page}) => {
      test.setTimeout(180_000);
      const guards = attachRuntimeGuards(page);
      for (const [width,height] of [[1440,900],[1280,330],[390,844],[844,390]]) {
        await page.setViewportSize({width,height});
        const base = width === 1280 || width === 390 ? PAGES_BASE_URL : ROOT_BASE_URL + '/';
        await page.goto(base + 'uni/');
        await waitForUniSettled(page);
        const metrics = await page.getByTestId('uni-webgl-canvas').evaluate((node: HTMLCanvasElement) => {
          const gl = node.getContext('webgl2')!;
          const r = node.getBoundingClientRect();
          const vb = document.querySelector<SVGSVGElement>('.uni-ov-svg')!.viewBox.baseVal;
          const info = gl.getExtension('WEBGL_debug_renderer_info');
          return {css:[r.width,r.height], backing:[node.width,node.height], svg:[vb.width,vb.height],
            drawing:[gl.drawingBufferWidth,gl.drawingBufferHeight], lost:gl.isContextLost(),error:gl.getError(),
            renderer:info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)};
        });
        console.log({width,height,dpr,metrics});
        expect(metrics.error).toBe(0);
        expect(metrics.lost).toBe(false);
        expect(metrics.backing).toEqual(metrics.drawing);
        metrics.css.forEach((v,i)=>{
          expect(metrics.svg[i]).toBeCloseTo(v,1);
          expect(metrics.drawing[i]).toBe(Math.round(v*dpr));
        });
        if (width >= 1280) {
          const inspector = page.getByTestId('uni-inspector-cell-slot');
          const point = await page.evaluate(()=>window.__uniSpatialDebug!.projectCell('g_layer_33'));
          expect(point).not.toBeNull();
          await page.mouse.click(point!.x,point!.y);
          await expect(inspector).toContainText('g_layer_33');
          await page.evaluate(()=>window.__uniSpatialDebug!.setView('joint_attn'));
          await waitForUniSettled(page);
          for (const h of [0,3,4,7]) {
            const p = await page.evaluate(h=>window.__uniSpatialDebug!.projectCell('softmax_overview',4,(h+.5)/8),h);
            expect(p).not.toBeNull();
            await page.mouse.move(p!.x,p!.y);
            await expect(inspector).toContainText('softmax_overview');
            await expect(inspector).toContainText('Q'+h);
            await expect(inspector).toContainText('KV'+Math.floor(h/4));
            await page.mouse.click(p!.x,p!.y);
            await expect(inspector).toContainText('Q'+h);
            console.log({width,dpr,h,x:p!.x,y:p!.y});
          }
        }
        await page.evaluate(()=>{
          window.__uniSpatialDebug!.setTaskMode('image_edit');
          window.__uniSpatialDebug!.setView('output_edit');
        });
        await waitForUniSettled(page);
        const strip=page.getByTestId('uni-pixel-strip');
        await expect(strip).toBeVisible();
        const bounds=await strip.boundingBox();
        expect(bounds!.y).toBeGreaterThanOrEqual(0);
        expect(bounds!.y+bounds!.height).toBeLessThanOrEqual(height);
        await strip.locator('canvas').last().scrollIntoViewIfNeeded();
        await page.evaluate(()=>window.__uniSpatialDebug!.startTour(22));
        const hud=page.getByTestId('uni-tour-hud');
        expect((await hud.boundingBox())!.height).toBeGreaterThan(85);
        await page.getByTestId('uni-tour-next-btn').click();
        expect((await getUniDebug(page)).tourBeatIndex).toBe(23);
      }
      guards.assertClean();
    });
  });
}

test('Exact ledger, keyboard scope, alternate exits and OPD session lock',async ({page})=>{
  test.setTimeout(120_000);
  const guards=attachRuntimeGuards(page);
  await page.goto(PAGES_BASE_URL+'uni/');
  await waitForUniSettled(page);
  const initial=await getUniDebug(page);
  const start=()=>page.evaluate(()=>window.__uniSpatialDebug!.startTour(2));
  await start();
  await page.locator('.uni-tour-ref-chip').filter({hasText:/^D5$/}).click();
  await expect(page.locator('.uni-ledger-card')).toHaveCount(1);
  await expect(page.getByTestId('uni-ledger-card-D5')).toBeVisible();
  const search=page.getByRole('searchbox',{name:/ledger/i});
  await search.fill('U1');
  await expect(page.locator('.uni-ledger-card')).toHaveCount(1);
  await search.fill('no-such-keyword');
  await expect(page.getByTestId('uni-ledger-empty')).toBeVisible();
  await search.press('Escape');
  await search.press('ArrowRight');
  expect((await getUniDebug(page)).tourBeatIndex).toBe(2);
  await page.getByTestId('uni-inspector-tab-ledger').press('ArrowLeft');
  await expect(page.getByTestId('uni-inspector-tab-architecture')).toBeFocused();
  expect((await getUniDebug(page)).tourBeatIndex).toBe(2);
  for (const how of ['tab','hotkey','debug','task']) {
    if (how!=='tab') await start();
    if (how==='tab') await page.getByTestId('uni-view-tab-joint_attn').click();
    if (how==='hotkey') {
      await page.evaluate(()=> (document.activeElement as HTMLElement)?.blur());
      await page.keyboard.press('1');
    }
    if (how==='debug') await page.evaluate(()=>window.__uniSpatialDebug!.setView('joint_attn'));
    if (how==='task') await page.evaluate(()=>window.__uniSpatialDebug!.setTaskMode('text_to_image'));
    await waitForUniSettled(page);
    expect(await getUniDebug(page)).toMatchObject({tourActive:false,prefillMode:initial.prefillMode,activeRecordId:initial.activeRecordId});
  }
  await page.getByTestId('uni-dock-play-pause').click();
  await page.evaluate(()=>window.__uniSpatialDebug!.setView('opd_readonly'));
  const locked=await getUniDebug(page);
  const key=await page.evaluate(()=>window.__uniSpatialDebug!.continuationKey());
  for(const name of ['step-back','step-forward','fork-branch','scrubber','execute-step','play-pause','task-image_edit','prefill-hf_faithful']){
    const control=page.getByTestId('uni-dock-'+name);
    await expect(control).toBeDisabled();
    await control.dispatchEvent(name === 'scrubber' ? 'input' : 'click');
  }
  await page.evaluate(()=>{
    const d=window.__uniSpatialDebug!;
    d.setTaskMode('image_edit');
    d.setPrefillMode('hf_faithful');
  });
  await waitFrames(page,4);
  const after=await getUniDebug(page);
  expect(after.activeRecordId).toBe(locked.activeRecordId);
  expect(after.taskMode).toBe(locked.taskMode);
  expect(after.memoryAudit).toEqual(locked.memoryAudit);
  expect(after.branchCount).toBe(locked.branchCount);
  expect(await page.evaluate(()=>window.__uniSpatialDebug!.continuationKey())).toBe(key);
  guards.assertClean();
});

test('WebGL2 restore twice on glass and sheets, allocation failure and clean retry',async ({page})=>{
  test.setTimeout(150_000);
  const guards=attachRuntimeGuards(page);
  await page.goto(ROOT_BASE_URL+'/uni/');
  await waitForUniSettled(page);
  const canvas=page.getByTestId('uni-webgl-canvas');
  const fallback=page.getByTestId('uni-webgl-fallback');
  const cycle=async (fail=false)=>{
    const counts=await canvas.evaluate(async (node:HTMLCanvasElement,fail)=>{
      const gl=node.getContext('webgl2')!;
      const ext=gl.getExtension('WEBGL_lose_context')!;
      const event=(type:string)=>new Promise<void>(resolve=>node.addEventListener(type,()=>resolve(),{once:true}));
      const lost=event('webglcontextlost');
      ext.loseContext();
      await lost;
      const allocate=gl.createBuffer,remove=gl.deleteBuffer;
      const live=new Set<WebGLBuffer>();
      let attempts=0;
      if(fail){
        gl.createBuffer=()=>{
          if(++attempts===3)return null as unknown as WebGLBuffer;
          const b=allocate.call(gl); if(b)live.add(b);return b;
        };
        gl.deleteBuffer=b=>{if(b)live.delete(b);remove.call(gl,b);};
      }
      const restored=event('webglcontextrestored');
      await new Promise(resolve=>setTimeout(resolve,100));
      ext.restoreContext();
      await restored;
      gl.createBuffer=allocate;
      gl.deleteBuffer=remove;
      return {attempts,live:live.size};
    },fail);
    if(fail){
      expect(counts.attempts).toBeGreaterThanOrEqual(3);
      expect(counts.live).toBe(0);
      await expect(fallback).toBeVisible();
      await expect(fallback).toHaveAttribute('role','alert');
    }else{
      await expect(fallback).toBeHidden();
      await waitForUniSettled(page);
    }
  };
  for(const mode of ['joint_attn','ball_tree'] as const){
    await page.evaluate(m=>window.__uniSpatialDebug!.setView(m),mode);
    await waitForUniSettled(page);
    const before=await getUniDebug(page);
    const pixels=await canvas.screenshot();
    for(let i=0;i<2;i++){
      await cycle();
      const after=await getUniDebug(page);
      expect(after.atlasKey).toBe(before.atlasKey);
      expect(after.activeRecordId).toBe(before.activeRecordId);
      expect(after.glErrorCount).toBe(0);
      expect((await canvas.screenshot()).equals(pixels)).toBe(true);
    }
  }
  await cycle(true);
  await cycle();
  await assertCanvasNonBlank(canvas,'retry after failed resource allocation');
  guards.assertClean();
});


test('Uni Issue Regressions: Visual Input sync (#26), Terminal Fork (#28), U-only D5 (#29), Collapsed Inspector a11y (#51), Tab Arrow Isolation (#52), Crop Dedup (#55)', async ({ page }) => {
  test.setTimeout(120_000);
  const guards = attachRuntimeGuards(page);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`${ROOT_BASE_URL}/uni/`, { waitUntil: 'networkidle' });
  await waitForUniSettled(page);

  // #26: Visual Input Emu3 codec-stream checkbox matches initial T2I stream, toggles on 1st click both ways, and locks on Edit round-trip
  await page.getByTestId('uni-view-tab-visual_input').click();
  await waitForUniSettled(page);
  const discCb = page.getByTestId('uni-visual-discrete-toggle');
  await expect(discCb).toBeVisible();
  await expect(discCb).not.toBeChecked();
  await expect(discCb).toBeEnabled();
  const t2iUOnlyKey = (await getUniDebug(page)).atlasKey;
  expect(t2iUOnlyKey).toContain(':u:');

  await discCb.click();
  await waitForUniSettled(page);
  await expect(discCb).toBeChecked();
  const t2iWithGKey = (await getUniDebug(page)).atlasKey;
  expect(t2iWithGKey).toContain(':ug:');
  expect(t2iWithGKey).not.toBe(t2iUOnlyKey);

  await discCb.click();
  await waitForUniSettled(page);
  await expect(discCb).not.toBeChecked();
  expect((await getUniDebug(page)).atlasKey).toBe(t2iUOnlyKey);

  await page.getByTestId('uni-dock-task-image_edit').click();
  await waitForUniSettled(page);
  await expect(discCb).toBeChecked();
  await expect(discCb).toBeDisabled();
  await expect(discCb.locator('..')).toHaveClass(/is-disabled/);
  await expect(discCb.locator('..')).toContainText(/required for Edit/i);
  expect((await getUniDebug(page)).atlasKey).toContain(':ug:');

  // #55: Crop toggle in Edit -> Output & Edit updates previews without re-uploading unchanged RG32F atlas
  await page.getByTestId('uni-view-tab-output_edit').click();
  await waitForUniSettled(page);
  const beforeCrop = await getUniDebug(page);
  expect(beforeCrop.rgbPreviewCount).toBe(4);
  const cropCb = page.getByTestId('uni-inspector-controls-slot').locator('input[type="checkbox"]').first();
  for (let i = 0; i < 6; i++) {
    await cropCb.click();
    await waitForUniSettled(page);
    const snap = await getUniDebug(page);
    expect(snap.atlasKey).toBe(beforeCrop.atlasKey);
    expect(snap.atlasUploadCount).toBe(beforeCrop.atlasUploadCount);
    expect(snap.rgbPreviewCount).toBe(i % 2 === 0 ? 3 : 4);
  }

  // Round-trip back to T2I on Visual Input restores editable unchecked checkbox
  await page.getByTestId('uni-view-tab-visual_input').click();
  await page.getByTestId('uni-dock-task-t2i').click();
  await waitForUniSettled(page);
  await expect(discCb).toBeEnabled();
  await expect(discCb).not.toBeChecked();
  expect((await getUniDebug(page)).atlasKey).toBe(t2iUOnlyKey);

  // #29 & #28: T2I (Elastic-Pruned) -> Ground & Understand disables Elastic-Pruned in BOTH Dock & Inspector with 34L explanation,
  // disables terminal Ground Fork with explanation, preserves historical Ground Fork, and preserves Elastic-Pruned when returning to T2I
  await page.getByTestId('uni-view-tab-macro').click();
  await waitForUniSettled(page);
  expect((await getUniDebug(page)).prefillMode).toBe('elastic_pruned');
  await expect(page.getByTestId('uni-inspector-d5-pruned')).toBeEnabled();

  for (const uTask of ['grounding', 'understanding'] as const) {
    await page.getByTestId(`uni-dock-task-${uTask}`).click();
    await waitForUniSettled(page);
    expect((await getUniDebug(page)).prefillMode).toBe('hf_faithful');
    await expect(page.getByTestId('uni-dock-prefill-elastic_pruned')).toBeDisabled();
    await expect(page.getByTestId('uni-dock-prefill-elastic_pruned')).toHaveAttribute('title', /34/);
    await expect(page.getByTestId('uni-inspector-d5-pruned')).toBeDisabled();
    await expect(page.getByTestId('uni-inspector-d5-pruned')).toHaveAttribute('title', /34/);
    await expect(page.getByTestId('uni-inspector-d5-uonly-note')).toBeVisible();
    await expect(page.getByTestId('uni-inspector-d5-hf')).toHaveClass(/is-active/);
    await expect(page.getByTestId('uni-inspector-diagnostics-slot')).toContainText('hf_faithful');
    await expect(page.getByTestId('uni-inspector-diagnostics-slot')).toContainText('34 / 34');
  }

  // #28: On completed Ground, Fork is disabled with explanation; scrubbing back to step 1 enables navigable non-terminal Fork
  await page.getByTestId('uni-dock-task-grounding').click();
  await waitForUniSettled(page);
  const forkBtn = page.getByTestId('uni-dock-fork-branch');
  await expect(forkBtn).toBeDisabled();
  await expect(forkBtn).toHaveAttribute('title', /completed|scrub/i);
  const groundBranchCount = (await getUniDebug(page)).branchCount;
  await page.getByTestId('uni-dock-step-back').click();
  await waitForUniSettled(page);
  await expect(forkBtn).toBeEnabled();
  await forkBtn.click();
  await waitForUniSettled(page);
  const afterFork = await getUniDebug(page);
  expect(afterFork.branchCount).toBe(groundBranchCount + 1);
  expect(afterFork.activeRecordId).not.toBeNull();

  // Returning to T2I preserves Elastic-Pruned and re-enables the toggle
  await page.getByTestId('uni-dock-task-t2i').click();
  await waitForUniSettled(page);
  expect((await getUniDebug(page)).prefillMode).toBe('elastic_pruned');
  await expect(page.getByTestId('uni-inspector-d5-pruned')).toBeEnabled();
  await expect(page.getByTestId('uni-inspector-d5-uonly-note')).toHaveCount(0);

  // #52: Both ArrowRight and ArrowLeft on Inspector tabs switch only tabs during and outside the tour
  const tabInspect = page.getByTestId('uni-inspector-tab-inspect');
  const tabArch = page.getByTestId('uni-inspector-tab-architecture');
  await tabInspect.focus();
  await page.keyboard.press('ArrowRight');
  await expect(tabArch).toBeFocused();
  await expect(tabArch).toHaveAttribute('aria-selected', 'true');
  await page.keyboard.press('ArrowLeft');
  await expect(tabInspect).toBeFocused();

  await page.getByTestId('uni-tour-launch-btn').click();
  await waitForUniSettled(page);
  expect((await getUniDebug(page)).tourBeatIndex).toBe(0);
  await tabInspect.focus();
  await page.keyboard.press('ArrowRight');
  await expect(tabArch).toBeFocused();
  expect((await getUniDebug(page)).tourBeatIndex).toBe(0);
  await page.keyboard.press('ArrowLeft');
  await expect(tabInspect).toBeFocused();
  expect((await getUniDebug(page)).tourBeatIndex).toBe(0);
  // Non-tab context still advances/retreats the tour with ArrowRight/ArrowLeft
  await page.evaluate(() => (document.activeElement as HTMLElement)?.blur());
  await page.keyboard.press('ArrowRight');
  await waitForUniSettled(page);
  expect((await getUniDebug(page)).tourBeatIndex).toBe(1);
  await page.keyboard.press('ArrowLeft');
  await waitForUniSettled(page);
  expect((await getUniDebug(page)).tourBeatIndex).toBe(0);
  await page.getByTestId('uni-tour-exit-btn').click();
  await waitForUniSettled(page);

  // #51: Collapsed Inspector excluded from Tab & Shift+Tab and a11y tree; closing while focused inside moves focus to visible toggle
  const drawer = page.getByTestId('uni-inspector-drawer');
  const toggleBtn = page.getByTestId('uni-inspector-toggle-btn');
  await page.getByTestId('uni-inspector-body').focus();
  await page.keyboard.press('i');
  await waitFrames(page, 2);
  await expect(drawer).toHaveClass(/is-collapsed/);
  await expect(drawer).toHaveAttribute('aria-hidden', 'true');
  expect(await drawer.evaluate((el) => (el as HTMLElement).inert)).toBe(true);
  await expect(toggleBtn).toBeFocused();

  // Tab past last dock button must NOT enter collapsed inspector
  await page.getByTestId('uni-dock-prefill-elastic_pruned').focus();
  await page.keyboard.press('Tab');
  expect(await drawer.evaluate((el) => el.contains(document.activeElement))).toBe(false);

  // Shift+Tab from first topbar focusable control must NOT enter collapsed inspector
  await page.getByTestId('uni-view-tab-macro').focus();
  await page.keyboard.press('Shift+Tab');
  expect(await drawer.evaluate((el) => el.contains(document.activeElement))).toBe(false);

  // Reopen Inspector: Tab from last dock button enters inspector cleanly, Shift+Tab leaves cleanly
  await toggleBtn.click();
  await waitFrames(page, 2);
  await expect(drawer).not.toHaveClass(/is-collapsed/);
  await expect(drawer).not.toHaveAttribute('aria-hidden', 'true');
  expect(await drawer.evaluate((el) => (el as HTMLElement).inert)).toBe(false);
  await page.getByTestId('uni-dock-prefill-elastic_pruned').focus();
  await page.keyboard.press('Tab');
  expect(await drawer.evaluate((el) => el.contains(document.activeElement))).toBe(true);
  await page.keyboard.press('Shift+Tab');
  expect(await drawer.evaluate((el) => el.contains(document.activeElement))).toBe(false);

  expect((await getUniDebug(page)).glErrorCount).toBe(0);
  guards.assertClean();
});

test.describe('Uni Phone 390x844 Touch & Keyboard Regressions (#53, #54)', () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });

  test('Edit RGB previews are keyboard & touch reachable (#53) and open Inspector never blocks Guided Tour controls (#54)', async ({ page }) => {
    test.setTimeout(120_000);
    const guards = attachRuntimeGuards(page);
    await page.goto(`${ROOT_BASE_URL}/uni/`, { waitUntil: 'networkidle' });
    await waitForUniSettled(page);

    // #53: Edit -> Output & Edit at 390x844 shows all 4 cards + captions reachable via keyboard & scroll
    await page.getByTestId('uni-dock-task-image_edit').click();
    await page.getByTestId('uni-view-tab-output_edit').click();
    await waitForUniSettled(page);

    const strip = page.getByTestId('uni-pixel-strip');
    await expect(strip).toBeVisible();
    expect(await strip.getAttribute('tabindex')).toBe('0');
    const cardIds = [
      'uni-pixel-card-output_edit_source',
      'uni-pixel-card-output_edit_letterboxed',
      'uni-pixel-card-output_edit_decoded',
      'uni-pixel-card-output_edit_cropped',
    ] as const;

    // Keyboard scroll through all 4 cards and verify each card + caption is inside the viewport & unclipped
    await strip.focus();
    await expect(strip).toBeFocused();
    for (let i = 0; i < cardIds.length; i++) {
      if (i > 0) {
        await page.keyboard.press('ArrowRight');
        await waitFrames(page, 2);
      }
      const check = await page.evaluate((id) => {
        const card = document.querySelector<HTMLElement>(`[data-testid="${id}"]`);
        const cap = card?.querySelector<HTMLElement>('.uni-pixel-caption');
        const stripEl = document.querySelector<HTMLElement>('[data-testid="uni-pixel-strip"]');
        if (!card || !cap || !stripEl) return null;
        const cr = card.getBoundingClientRect();
        const capr = cap.getBoundingClientRect();
        const sr = stripEl.getBoundingClientRect();
        return {
          inStripX: cr.left >= sr.left - 4 && cr.right <= sr.right + 4,
          inStripY: cr.top >= sr.top - 2 && capr.bottom <= sr.bottom + 2,
          inViewport: cr.top >= 0 && capr.bottom <= 844 && cr.left >= 0 && cr.right <= 390,
          overflowY: card.scrollHeight > card.clientHeight + 1,
        };
      }, cardIds[i]);
      expect(check, `Card ${cardIds[i]} must be fully visible after keyboard step ${i}`).toEqual({
        inStripX: true,
        inStripY: true,
        inViewport: true,
        overflowY: false,
      });
    }
    // ArrowLeft returns cleanly back to source card
    for (let i = 0; i < 3; i++) {
      await page.keyboard.press('ArrowLeft');
      await waitFrames(page, 1);
    }
    expect(await strip.evaluate((el) => el.scrollLeft)).toBeLessThanOrEqual(4);

    // #54: Open Inspector FIRST at 390x844, then launch Guided Tour -> Next, Prev, Exit must be hit-testable & touch-activatable
    await page.getByTestId('uni-inspector-toggle-btn').tap();
    await waitFrames(page, 2);
    const drawer = page.getByTestId('uni-inspector-drawer');
    await expect(drawer).not.toHaveClass(/is-collapsed/);

    await page.getByTestId('uni-tour-launch-btn').tap();
    await waitForUniSettled(page);
    expect((await getUniDebug(page)).tourActive).toBe(true);
    await expect(drawer).toHaveClass(/is-collapsed/);

    const hitCheck = await page.evaluate(() => {
      const checkBtn = (id: string) => {
        const el = document.querySelector<HTMLElement>(`[data-testid="${id}"]`);
        if (!el) return { reachable: false, id };
        const r = el.getBoundingClientRect();
        const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
        return {
          id,
          inViewport: r.top >= 0 && r.bottom <= 844 && r.left >= 0 && r.right <= 390,
          reachable: el === hit || (hit !== null && el.contains(hit)),
        };
      };
      return [
        checkBtn('uni-tour-next-btn'),
        checkBtn('uni-tour-prev-btn'),
        checkBtn('uni-tour-exit-btn'),
      ];
    });
    expect(hitCheck).toEqual([
      { id: 'uni-tour-next-btn', inViewport: true, reachable: true },
      { id: 'uni-tour-prev-btn', inViewport: true, reachable: true },
      { id: 'uni-tour-exit-btn', inViewport: true, reachable: true },
    ]);

    // Real touch activation of Next -> Prev -> Exit
    await page.getByTestId('uni-tour-next-btn').tap();
    await waitForUniSettled(page);
    expect((await getUniDebug(page)).tourBeatIndex).toBe(1);

    await page.getByTestId('uni-tour-prev-btn').tap();
    await waitForUniSettled(page);
    expect((await getUniDebug(page)).tourBeatIndex).toBe(0);

    await page.getByTestId('uni-tour-exit-btn').tap();
    await waitForUniSettled(page);
    expect((await getUniDebug(page)).tourActive).toBe(false);

    expect((await getUniDebug(page)).glErrorCount).toBe(0);
    guards.assertClean();
  });
});
