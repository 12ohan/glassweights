import { expect, test, type Page } from '@playwright/test';
import { PAGES_BASE_PATH, PAGES_BASE_URL, ROOT_BASE_URL } from '../../playwright.config';
import type { DiffusionSpatialDebugHandle } from '../../src/diffusion/app/spatialApp';
import {
  assertCanvasNonBlank,
  assertCleanUiStrings,
  attachRuntimeGuards,
  waitForAppSettled,
  waitFrames,
} from './helpers';

declare global {
  interface Window {
    __diffusionSpatialDebug?: DiffusionSpatialDebugHandle;
  }
}

const waitForDiffusionSettled = (page: Page) => waitForAppSettled(page, 'diffusion');

async function getDiffusionDebug(page: Page): Promise<DiffusionSpatialDebugHandle> {
  const snapshot = await page.evaluate(() => {
    const d = window.__diffusionSpatialDebug;
    if (!d) return null;
    return {
      viewMode: d.viewMode,
      maskTab: d.maskTab,
      layerIndex: d.layerIndex,
      glErrorCount: d.glErrorCount,
      lastGlError: d.lastGlError,
      frameCount: d.frameCount,
      atlasUploadCount: d.atlasUploadCount,
      atlasWidth: d.atlasWidth,
      atlasHeight: d.atlasHeight,
      atlasKey: d.atlasKey,
      recordCount: d.recordCount,
      kvSeqLen: d.kvSeqLen,
      mode: d.mode,
      loraActiveOnDraft: d.loraActiveOnDraft,
      rafActive: d.rafActive,
      tourActive: d.tourActive,
      tourInitialized: d.tourInitialized,
      tourBeatIndex: d.tourBeatIndex,
      tourTotalBeats: d.tourTotalBeats,
      inspectorTab: d.inspectorTab,
      inspectorOpen: d.inspectorOpen,
      branchCount: d.branchCount,
      activeBranchId: d.activeBranchId,
      activeRecordId: d.activeRecordId,
      retainedBytes: d.retainedBytes,
    };
  });
  expect(snapshot, 'window.__diffusionSpatialDebug must be populated').not.toBeNull();
  return snapshot!;
}

const ALL_SPATIAL_VIEWS = [
  'macro',
  'gqa_rope',
  'swiglu',
  'mask_explorer',
  'spec_verify',
  'embedding',
  'output',
] as const;

const ALL_MASK_TABS = [
  'joint_training',
  'ar_causal',
  'block_bidir',
  'causal_commit_verify',
  'vlm_quadratic_ss',
] as const;

test.describe('Nemotron-Labs-Diffusion-14B · Full Chromium WebGL2 E2E Suite', () => {
  test('1. Root /diffusion/ Boot, All 7 Spatial Views, 5 Mask Tabs & 2D RoPE Phasor Inset', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/diffusion/`, { waitUntil: 'networkidle' });
    await waitForDiffusionSettled(page);

    await expect(page.getByTestId('diffusion-app')).toBeVisible();
    const canvas = page.getByTestId('diffusion-canvas');
    await expect(canvas).toBeVisible();
    await expect(page.locator('.df-webgl-fallback')).toBeHidden();
    await assertCanvasNonBlank(canvas, 'Root /diffusion/ Macro initial frame');

    const initDbg = await getDiffusionDebug(page);
    expect(initDbg.glErrorCount).toBe(0);
    expect(initDbg.viewMode).toBe('macro');
    expect(initDbg.frameCount).toBeGreaterThan(0);

    const epistemicNote = page.getByTestId('diffusion-epistemic-note');
    await expect(epistemicNote).toBeVisible();
    await expect(epistemicNote).toContainText('40L');

    await expect(page.getByTestId('nav-to-nano')).toHaveAttribute('href', '/');
    await expect(page.getByTestId('nav-to-twotower')).toHaveAttribute('href', '/twotower/');

    // Sweep all 7 spatial views
    for (const view of ALL_SPATIAL_VIEWS) {
      await page.getByTestId(`diffusion-view-${view}`).click();
      await waitForDiffusionSettled(page);

      const dbg = await getDiffusionDebug(page);
      expect(dbg.viewMode).toBe(view);
      expect(dbg.glErrorCount).toBe(0);
      await assertCanvasNonBlank(canvas, `View ${view}`);

      if (view === 'gqa_rope') {
        const phasor = page.getByTestId('diffusion-rope-phasor');
        await expect(phasor).toBeVisible();

        // Scrub to p = 17 to cross p = 16 Llama-4 boundary (1.0000 -> 1.0693)
        const scrubber = page.getByTestId('diffusion-rope-pos-scrubber');
        await scrubber.evaluate((el) => {
          const input = el as HTMLInputElement;
          input.value = '17';
          input.dispatchEvent(new Event('input', { bubbles: true }));
        });
        await waitFrames(page, 2);
        await expect(phasor).toContainText('p = 17');
        await expect(phasor).toContainText('1.0693');

        // Switch across all 4 dyadic YaRN rotary planes (0..3)
        for (let planeIdx = 0; planeIdx < 4; planeIdx++) {
          const planeBtn = page.getByTestId(`diffusion-rope-plane-${planeIdx}`);
          await planeBtn.click();
          await waitFrames(page, 2);
          await expect(planeBtn).toHaveAttribute('aria-pressed', 'true');
        }
        await page.getByTestId('diffusion-rope-pos-sync').click();
        await waitFrames(page, 2);
      }

      if (view === 'mask_explorer') {
        for (const tab of ALL_MASK_TABS) {
          const tabBtn = page.getByTestId(`diffusion-mask-tab-${tab}`);
          await tabBtn.click();
          await waitForDiffusionSettled(page);
          await expect(tabBtn).toHaveAttribute('aria-selected', 'true');
          const maskDbg = await getDiffusionDebug(page);
          expect(maskDbg.maskTab).toBe(tab);
          expect(maskDbg.glErrorCount).toBe(0);
          await assertCanvasNonBlank(canvas, `Mask Explorer tab ${tab}`);
        }
      }
    }

    expect(guards.loadedJsAssets.length).toBeGreaterThan(0);
    expect(guards.loadedCssAssets.length).toBeGreaterThan(0);
    guards.assertClean();
  });

  test('2. All 4 Live Execution Modes, Graceful Re-Prefill Flow & Unified Timeline Branching', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/diffusion/`, { waitUntil: 'networkidle' });
    await waitForDiffusionSettled(page);

    const canvas = page.getByTestId('diffusion-canvas');
    const stepBtn = page.getByTestId('diffusion-step-btn');
    const timelineDock = page.getByTestId('diffusion-timeline-dock');
    await expect(timelineDock).toBeVisible();

    // 1. Step in AR
    await stepBtn.click();
    await waitForDiffusionSettled(page);
    let dbg = await getDiffusionDebug(page);
    expect(dbg.mode).toBe('ar');
    expect(dbg.recordCount).toBe(2);
    expect(dbg.kvSeqLen).toBeGreaterThanOrEqual(9);

    // 2. Switch to DLM Causal & step
    await page.getByTestId('diffusion-mode-dlm_causal').click();
    await waitForDiffusionSettled(page);
    await expect(page.getByTestId('diffusion-reprefill-banner')).toBeHidden();
    await stepBtn.click();
    await waitForDiffusionSettled(page);
    dbg = await getDiffusionDebug(page);
    expect(dbg.mode).toBe('dlm');
    expect(dbg.recordCount).toBe(3);

    // 3. Switch to DLM Bidir -> KvProvenanceMismatchError banner -> Confirm Re-Prefill -> Step
    await page.getByTestId('diffusion-mode-dlm_bidir').click();
    await waitFrames(page, 2);
    const reprefillBanner = page.getByTestId('diffusion-reprefill-banner');
    await expect(reprefillBanner).toBeVisible();
    await expect(reprefillBanner).toContainText('KV provenance guard');

    await page.getByTestId('diffusion-reprefill-confirm-btn').click();
    await waitForDiffusionSettled(page);
    await expect(reprefillBanner).toBeHidden();
    await stepBtn.click();
    await waitForDiffusionSettled(page);
    dbg = await getDiffusionDebug(page);
    expect(dbg.mode).toBe('dlm');
    expect(dbg.recordCount).toBe(5);

    // 4. Rewind via timeline click on first causal node (Prefill) -> switch to linear_spec & step
    const firstBranchFirstNode = timelineDock
      .locator('.df-timeline-branch')
      .first()
      .locator('.df-timeline-node')
      .first();
    await expect(firstBranchFirstNode).toContainText('Prefill');
    await firstBranchFirstNode.click();
    await waitForDiffusionSettled(page);

    await page.getByTestId('diffusion-mode-linear_spec').click();
    await waitForDiffusionSettled(page);
    await expect(reprefillBanner).toBeHidden();
    await stepBtn.click();
    await waitForDiffusionSettled(page);
    dbg = await getDiffusionDebug(page);
    expect(dbg.mode).toBe('linear_spec');
    expect(dbg.branchCount).toBeGreaterThanOrEqual(2);
    expect(dbg.loraActiveOnDraft).toBe(false);

    // 5. Rewind again -> switch to linear_spec_lora & step
    await firstBranchFirstNode.click();
    await waitForDiffusionSettled(page);
    await page.getByTestId('diffusion-mode-linear_spec_lora').click();
    await waitForDiffusionSettled(page);
    await stepBtn.click();
    await waitForDiffusionSettled(page);
    dbg = await getDiffusionDebug(page);
    expect(dbg.mode).toBe('linear_spec_lora');
    expect(dbg.branchCount).toBeGreaterThanOrEqual(2);
    expect(dbg.loraActiveOnDraft).toBe(true);

    // 6. Verify Spec & KV view renders non-blank
    await page.getByTestId('diffusion-view-spec_verify').click();
    await waitForDiffusionSettled(page);
    await assertCanvasNonBlank(canvas, 'Spec Verify after Linear Spec + LoRA cycle');
    expect((await getDiffusionDebug(page)).glErrorCount).toBe(0);

    guards.assertClean();
  });

  test('3. Guided 4-Act / 26-Beat Tour, Exact Free-Explore Restoration, 3-Tab Inspector & WAI-ARIA + Idle-RAF', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/diffusion/`, { waitUntil: 'networkidle' });
    await waitForDiffusionSettled(page);

    // Perform distinct Free-Explore edits before entering Tour
    await page.getByTestId('diffusion-step-btn').click();
    await waitForDiffusionSettled(page);
    await page.getByTestId('diffusion-view-gqa_rope').click();
    await waitForDiffusionSettled(page);
    await page.getByTestId('diffusion-layer-select').selectOption('4');
    await waitForDiffusionSettled(page);

    const preTour = await getDiffusionDebug(page);
    expect(preTour.viewMode).toBe('gqa_rope');
    expect(preTour.layerIndex).toBe(4);
    expect(preTour.recordCount).toBe(2);

    // Enter Guided Tour
    const tourToggle = page.getByTestId('diffusion-tour-toggle');
    await tourToggle.click();
    await waitForDiffusionSettled(page);

    const tourHud = page.getByTestId('diffusion-tour-hud');
    await expect(tourHud).toBeVisible();
    await expect(tourToggle).toHaveAttribute('aria-pressed', 'true');
    await expect(tourHud).toContainText('Beat 1 / 26');

    const tourDbg = await getDiffusionDebug(page);
    expect(tourDbg.tourActive).toBe(true);
    expect(tourDbg.tourTotalBeats).toBe(26);

    // Visit Acts 1..4 and advance beats
    for (const actNum of [1, 2, 3, 4] as const) {
      await page.getByTestId(`diffusion-tour-act-${actNum}`).click();
      await waitForDiffusionSettled(page);
      assertCleanUiStrings(await tourHud.textContent(), `Tour Act ${actNum}`);

      if (actNum < 4) {
        await page.getByTestId('diffusion-tour-next').click();
        await waitForDiffusionSettled(page);
        assertCleanUiStrings(await tourHud.textContent(), `Tour Act ${actNum} + Next`);
      }
    }

    // Exit Tour -> verify EXACT Free-Explore restoration
    await page.getByTestId('diffusion-tour-exit').click();
    await waitForDiffusionSettled(page);

    await expect(tourHud).toBeHidden();
    await expect(tourToggle).toHaveAttribute('aria-pressed', 'false');
    const restored = await getDiffusionDebug(page);
    expect(restored.tourActive).toBe(false);
    expect(restored.activeRecordId).toBe(preTour.activeRecordId);
    expect(restored.activeBranchId).toBe(preTour.activeBranchId);
    expect(restored.branchCount).toBe(preTour.branchCount);
    expect(restored.recordCount).toBe(preTour.recordCount);
    expect(restored.kvSeqLen).toBe(preTour.kvSeqLen);
    expect(restored.mode).toBe(preTour.mode);
    expect(restored.viewMode).toBe(preTour.viewMode);
    expect(restored.layerIndex).toBe(preTour.layerIndex);

    // Open 3-tab Inspector
    await page.getByTestId('diffusion-inspector-toggle').click();
    const drawer = page.getByTestId('diffusion-inspector-drawer');
    const panel = page.getByTestId('diffusion-inspector-panel');
    await expect(drawer).toBeVisible();

    // Tab 1: Inspect
    await expect(page.getByTestId('diffusion-inspector-tab-inspect')).toHaveAttribute(
      'aria-selected',
      'true',
    );
    assertCleanUiStrings(await panel.textContent(), 'Inspector Inspect tab');

    // Tab 2: Architecture
    await page.getByTestId('diffusion-inspector-tab-architecture').click();
    await expect(panel).toContainText('25.16 GiB');
    await expect(panel).toContainText('180.00 MiB');
    await expect(panel).toContainText('16,384');
    await expect(panel).toContainText('12.00 MiB');
    assertCleanUiStrings(await panel.textContent(), 'Inspector Architecture tab');

    // Tab 3: Ledger (D1-D24) + Search D19
    const ledgerTab = page.getByTestId('diffusion-inspector-tab-ledger');
    await ledgerTab.click();
    await expect(panel).toContainText('24 / 24 discrepancies');
    await page.getByTestId('diffusion-ledger-search').fill('D19');
    await expect(page.getByTestId('diffusion-ledger-row-D19')).toBeVisible();
    await expect(panel).toContainText('1 / 24 discrepancies');
    assertCleanUiStrings(await panel.textContent(), 'Inspector Ledger tab');
    assertCleanUiStrings(await page.locator('body').textContent(), 'Full document body');

    // Keyboard roving tabindex (Home / ArrowRight / End) on Inspector tablist
    await ledgerTab.focus();
    await page.keyboard.press('Home');
    await expect(page.getByTestId('diffusion-inspector-tab-inspect')).toBeFocused();
    await expect(page.getByTestId('diffusion-inspector-tab-inspect')).toHaveAttribute('tabindex', '0');
    await page.keyboard.press('ArrowRight');
    await expect(page.getByTestId('diffusion-inspector-tab-architecture')).toBeFocused();
    await page.keyboard.press('End');
    await expect(ledgerTab).toBeFocused();

    // Keyboard roving tabindex (Home / ArrowRight / End) on Top view tablist
    const gqaTab = page.getByTestId('diffusion-view-gqa_rope');
    await gqaTab.focus();
    await page.keyboard.press('Home');
    await expect(page.getByTestId('diffusion-view-macro')).toBeFocused();
    await expect(page.getByTestId('diffusion-view-macro')).toHaveAttribute('tabindex', '0');
    await page.keyboard.press('ArrowRight');
    await expect(gqaTab).toBeFocused();
    await page.keyboard.press('End');
    await expect(page.getByTestId('diffusion-view-output')).toBeFocused();
    await waitForDiffusionSettled(page);

    // Escape closes Inspector
    await page.keyboard.press('Escape');
    await expect(drawer).toBeHidden();

    // Strict idle-RAF sleep & zero GL errors
    await waitForDiffusionSettled(page);
    await page.waitForTimeout(250);
    const idle1 = await getDiffusionDebug(page);
    await page.waitForTimeout(250);
    const idle2 = await getDiffusionDebug(page);
    expect(idle2.rafActive).toBe(false);
    expect(idle2.frameCount - idle1.frameCount).toBe(0);
    expect(idle2.glErrorCount).toBe(0);

    guards.assertClean();
  });

  test('4. Responsive Viewports (1440×900, 1024×800, 390×844)', async ({ page }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/diffusion/`, { waitUntil: 'networkidle' });

    const viewports = [
      { width: 1440, height: 900 },
      { width: 1024, height: 800 },
      { width: 390, height: 844 },
    ] as const;

    for (const vp of viewports) {
      await page.setViewportSize(vp);
      await waitForDiffusionSettled(page);

      const canvas = page.getByTestId('diffusion-canvas');
      await expect(canvas).toBeVisible();
      await assertCanvasNonBlank(canvas, `Viewport ${vp.width}x${vp.height}`);

      await expect(page.getByTestId('diffusion-step-btn')).toBeVisible();
      await expect(page.getByTestId('diffusion-mode-ar')).toBeVisible();
      await expect(page.getByTestId('model-switcher-trigger')).toBeVisible();

      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - window.innerWidth,
      );
      expect(overflow, `Zero horizontal overflow at ${vp.width}x${vp.height}`).toBeLessThanOrEqual(
        1,
      );

      const dbg = await getDiffusionDebug(page);
      expect(dbg.glErrorCount).toBe(0);
    }

    guards.assertClean();
  });

  test(`5. GitHub Pages Subpath ${PAGES_BASE_PATH}diffusion/ Parity (HTTP 200 Assets, RoPE GQA, Tour & Architecture)`, async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${PAGES_BASE_URL}diffusion/`, { waitUntil: 'networkidle' });
    await waitForDiffusionSettled(page);

    const subpathJs = guards.loadedJsAssets.filter((u) => u.includes(`${PAGES_BASE_PATH}assets/`));
    const subpathCss = guards.loadedCssAssets.filter((u) => u.includes(`${PAGES_BASE_PATH}assets/`));
    expect(subpathJs.length, `Expected ${PAGES_BASE_PATH}assets/*.js HTTP 200`).toBeGreaterThan(0);
    expect(subpathCss.length, `Expected ${PAGES_BASE_PATH}assets/*.css HTTP 200`).toBeGreaterThan(0);

    await expect(page.getByTestId('nav-to-nano')).toHaveAttribute('href', PAGES_BASE_PATH);
    await expect(page.getByTestId('nav-to-twotower')).toHaveAttribute(
      'href',
      `${PAGES_BASE_PATH}twotower/`,
    );
    await expect(page.getByTestId('nav-to-uni')).toHaveAttribute('href', `${PAGES_BASE_PATH}uni/`);

    const diffCanvas = page.getByTestId('diffusion-canvas');
    await expect(diffCanvas).toBeVisible();
    await assertCanvasNonBlank(diffCanvas, `Subpath ${PAGES_BASE_PATH}diffusion/ Macro`);

    await page.getByTestId('diffusion-view-gqa_rope').click();
    await waitForDiffusionSettled(page);
    await expect(page.getByTestId('diffusion-rope-phasor')).toBeVisible();
    await assertCanvasNonBlank(diffCanvas, `Subpath ${PAGES_BASE_PATH}diffusion/ RoPE GQA`);

    await page.getByTestId('diffusion-tour-toggle').click();
    await waitForDiffusionSettled(page);
    await expect(page.getByTestId('diffusion-tour-hud')).toBeVisible();
    await page.getByTestId('diffusion-tour-exit').click();
    await waitForDiffusionSettled(page);

    await page.getByTestId('diffusion-inspector-toggle').click();
    await page.getByTestId('diffusion-inspector-tab-architecture').click();
    await expect(page.getByTestId('diffusion-inspector-panel')).toContainText('25.16 GiB');
    expect((await getDiffusionDebug(page)).glErrorCount).toBe(0);

    guards.assertClean();
  });
});

test('Rewind: separate recorded mode, pending intent and epoch-bound consent', async ({page}) => {
  const guards = attachRuntimeGuards(page);
  await page.goto(ROOT_BASE_URL + '/diffusion/');
  await waitForDiffusionSettled(page);
  const id = (name:string) => page.getByTestId('diffusion-'+name);
  const click = (name:string) => id(name).click();
  const banner = id('reprefill-banner');
  await click('mode-linear_spec_lora');
  await expect(id('mode-linear_spec_lora')).toHaveAttribute('aria-pressed','true');
  expect((await getDiffusionDebug(page)).mode).toBe('ar');
  await click('mode-dlm_bidir');
  await click('reprefill-confirm-btn');
  await click('step-back-btn');
  await click('step-btn');
  await expect(banner).toBeVisible();
  await click('reprefill-cancel-btn');
  await click('run-btn');
  await expect(banner).toBeVisible();
  await click('step-forward-btn');
  await expect(banner).toBeHidden();
  await id('reprefill-confirm-btn').evaluate(b=>(b as HTMLButtonElement).click());
  expect((await getDiffusionDebug(page)).recordCount).toBe(2);
  await page.locator('.df-timeline-node').first().click();
  await click('step-btn');
  await click('reprefill-confirm-btn');
  expect((await getDiffusionDebug(page)).recordCount).toBe(4);
  await click('step-back-btn');
  await click('step-back-btn');
  await click('timeline-delete-branch-1');
  expect((await getDiffusionDebug(page)).activeBranchId).toBe('branch-2');
  await click('run-btn');
  await click('reprefill-confirm-btn');
  await expect(banner).toBeHidden();
  await expect(page.locator('.df-timeline-node.is-active').first()).toHaveAttribute('title',/block_bidirectional/);
  guards.assertClean();
});

import { createDefaultDiffusionModel, createDiffusionSession } from '../../src/diffusion';
import { buildDiffusionSpatialScene, DEFAULT_DIFFUSION_FOCUS_STATE, resolveDiffusionSessionContext } from '../../src/diffusion/scene';
import { buildCameraSnapshot, fitPerspectiveToBounds, makeViewportMetrics, DEFAULT_FOV_DEG, projectWorldToClientCss } from '../../src/render/camera';
import { localToWorldOnFrame } from '../../src/render/sheetFrame';
import { clientPointToRay, pickMacroBay } from '../../src/render/pick';

for (const [width,height] of [[1440,900],[1280,330]]) {
  test(`Real WebGL2 verifier pick and phasor ${width}x${height}`, async ({page}) => {
    const guards=attachRuntimeGuards(page);
    await page.setViewportSize({width,height});
    await page.emulateMedia({reducedMotion:'reduce'});
    await page.goto(ROOT_BASE_URL+'/diffusion/');
    await waitForDiffusionSettled(page);
    const id=(s:string)=>page.getByTestId('diffusion-'+s);
    for (const s of ['mode-linear_spec_lora','step-btn','view-gqa_rope']) await id(s).click();
    await waitForDiffusionSettled(page);
    const s=createDiffusionSession(createDefaultDiffusionModel());
    s.step(); s.updateConfig({mode:'linear_spec_lora'}); s.step();
    const ctx=resolveDiffusionSessionContext(s);
    const scene=buildDiffusionSpatialScene(ctx,{...DEFAULT_DIFFUSION_FOCUS_STATE,viewMode:'gqa_rope'});
    const rect=(await id('canvas').boundingBox())!;
    const metrics=makeViewportMetrics(rect.x,rect.y,rect.width,rect.height);
    const pose=fitPerspectiveToBounds(scene.fitBounds,scene.defaultCameraAzimuthDeg,
      scene.defaultCameraElevationDeg,rect.width,rect.height,DEFAULT_FOV_DEG,.84);
    const snap=buildCameraSnapshot(pose,scene.fitBounds,metrics);
    const b=scene.solidPickBoxes.find(v=>v.tensorKey==='q_rot')!;
    const center=projectWorldToClientCss(localToWorldOnFrame(b.frame!,0,.5,0),snap);
    const x=Math.round(center.x), y=Math.round(center.y);
    const hit=pickMacroBay(clientPointToRay(x,y,snap),scene.solidPickBoxes,scene.fasciaPickBoxes)!;
    expect(hit.tensorKey).toBe('q_rot');
    const p=8+hit.hitRow!;
    const value=ctx.resolveLayerTrace(0).attention.qRot[hit.hitRow!*256+hit.hitCol!];
    // A shorter hover formula must not resize the viewport between move,
    // pointerdown (hover cleared) and pointerup (pin).
    await page.mouse.move(x, y);
    await waitFrames(page, 2);
    await expect(id('formula-dock')).toContainText(value.toPrecision(6));
    expect(await id('canvas').boundingBox()).toEqual(rect);
    await page.mouse.down();
    await waitFrames(page, 2);
    expect(await id('canvas').boundingBox()).toEqual(rect);
    await page.mouse.up();
    await waitFrames(page, 2);
    expect(await id('canvas').boundingBox()).toEqual(rect);
    await expect(id('formula-dock')).toContainText(value.toPrecision(6));
    await expect(id('formula-dock')).toContainText('q_rot');
    await expect(id('formula-dock')).toContainText('p='+p);
    await expect(id('rope-phasor')).toContainText(`pQ=${p}, pK=${p}`);
    const arcs=new Set<string|null>();
    for(const pos of [15,16,17,31]) {
      await id('rope-pos-scrubber').evaluate((e,v)=>{
        (e as HTMLInputElement).value=String(v);
        e.dispatchEvent(new Event('input'));
      },pos);
      arcs.add(await page.locator('.df-ph-arc').getAttribute('d'));
    }
    expect(arcs.size).toBe(4);
    expect((await getDiffusionDebug(page)).glErrorCount).toBe(0);
    guards.assertClean();
  });
}

for (const [width, height] of [[1440, 900], [1280, 330], [390, 844]]) {
  test(`Compact tour and joint phasor controls ${width}x${height}`, async ({ page }) => {
    const guards = attachRuntimeGuards(page);
    await page.setViewportSize({ width, height });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.goto(ROOT_BASE_URL + '/diffusion/');
    await waitForDiffusionSettled(page);
    const id = (s: string) => page.getByTestId('diffusion-' + s);
    const trigger = page.getByTestId('model-switcher-trigger');
    await trigger.press('ArrowDown');
    await page.keyboard.press('End');
    const last = page.getByTestId('model-switcher-menu').locator('a').last();
    await expect(last).toBeFocused();
    await expect(last).toBeInViewport({ ratio: .99 });
    await last.click({ trial: true });
    await page.keyboard.press('Escape');
    await id('view-gqa_rope').click();
    const toggle = id('rope-phasor-toggle');
    for (const open of [true, false]) {
      if ((await toggle.getAttribute('aria-expanded') === 'true') !== open) await toggle.click();
      if (open) {
        await expect(page.locator('.df-phasor-svg')).toBeInViewport({ ratio: .98 });
        const scrub = id('rope-pos-scrubber');
        await expect(scrub).toBeInViewport({ ratio: .98 });
        await scrub.click();
        await scrub.press('End');
        await expect(scrub).toHaveValue('31');
      }
      const before = await getDiffusionDebug(page);
      await id('tour-toggle').click();
      for (const name of ['tour-next', 'tour-exit', 'tour-act-2']) {
        await expect(id(name)).toBeInViewport({ ratio: .98 });
        await id(name).click({ trial: true });
      }
      await expect(id('tour-hud')).toContainText('NOT 14B checkpoint weights');
      await id('tour-next').press('Enter');
      await expect(id('tour-hud')).toContainText('Beat 2 / 26');
      await id('tour-act-2').click();
      await toggle.click();
      if (!open) {
        await page.setViewportSize({ width: width > 800 ? 390 : 1280, height: 830 });
        await waitFrames(page, 2);
      }
      await id('tour-exit').click();
      await expect(toggle).toHaveAttribute('aria-expanded', String(open));
      await expect(id('tour-toggle')).toBeFocused();
      const after = await getDiffusionDebug(page);
      expect(after.activeRecordId).toBe(before.activeRecordId);
      expect(after.glErrorCount).toBe(0);
    }
    guards.assertClean();
  });
}

for (const fail of [false, true]) {
  test('Recover WebGL2 context ' + (fail ? 'with injected program failure' : 'and upload before drawing'),
    async ({ page, browser }) => {
      const guards = attachRuntimeGuards(page);
      await page.goto(PAGES_BASE_URL + 'diffusion/');
      await waitForDiffusionSettled(page);
      const canvas = page.getByTestId('diffusion-canvas');
      await page.getByTestId('diffusion-view-gqa_rope').click();
      await waitForDiffusionSettled(page);
      const initial = await canvas.screenshot();
      const before = await getDiffusionDebug(page);
      const renderer = await canvas.evaluate((c, fail) => {
        const gl = (c as HTMLCanvasElement).getContext('webgl2')!;
        const ext = gl.getExtension('WEBGL_lose_context')!;
        const info = gl.getExtension('WEBGL_debug_renderer_info')!;
        const renderer = gl.getParameter(info.UNMASKED_RENDERER_WEBGL);
        Object.assign(window, { restoreTestContext: () => ext.restoreContext() });
        if (fail) {
          const create = gl.createProgram.bind(gl);
          Object.assign(gl, { createProgram() { gl.createProgram = create; return null; } });
        }
        ext.loseContext();
        return renderer;
      }, fail);
      console.log('Chromium', browser.version(), renderer);
      const notice = page.locator('.df-webgl-fallback');
      await expect(notice).toBeVisible();
      await expect(page.getByTestId('diffusion-live-region')).toContainText(/context lost/i);
      await page.evaluate(() => (window as unknown as Window & { restoreTestContext(): void }).restoreTestContext());
      if (fail) {
        await expect(notice).toContainText(/reload/i);
        await waitFrames(page, 5);
        const after = await getDiffusionDebug(page);
        expect(after.rafActive).toBe(false);
        expect(after.atlasUploadCount).toBe(before.atlasUploadCount);
        await expect(notice).toBeVisible();
      } else {
        await expect(notice).toBeHidden();
        await waitForDiffusionSettled(page);
        const after = await getDiffusionDebug(page);
        expect(after.atlasUploadCount).toBeGreaterThan(before.atlasUploadCount);
        expect(after.glErrorCount).toBe(0);
        expect((await canvas.screenshot()).equals(initial)).toBe(true);
      }
      guards.assertClean();
    });
}

test('SwiGLU visible-count boundaries and ten live reveal inputs', async ({ page }) => {
  const guards = attachRuntimeGuards(page);
  await page.goto(ROOT_BASE_URL + '/diffusion/');
  await waitForDiffusionSettled(page);
  const id = (s: string) => page.getByTestId('diffusion-' + s);
  await id('mode-linear_spec_lora').click();
  await id('step-btn').click();
  await id('view-swiglu').click();
  await waitForDiffusionSettled(page);
  const set = async (v: number) => {
    await id('swiglu-reveal').evaluate((el, pct) => {
      (el as HTMLInputElement).value = String(pct);
      el.dispatchEvent(new Event('input'));
    }, v);
    await waitFrames(page, 2);
  };
  const pixels = [];
  for (const amount of [0, 100 / (4 * 24), 50, 100]) {
    await set(amount);
    const val = await id('formula-dock').locator('.df-formula-val').textContent();
    if (amount) expect(val).toMatch(/= [+-]?\d/);
    else expect(val).toContain('uncomputed');
    pixels.push(await id('canvas').screenshot());
  }
  for (let i = 1; i < pixels.length; i++) expect(pixels[i].equals(pixels[i-1])).toBe(false);

  await id('canvas').evaluate(c => {
    const gl = (c as HTMLCanvasElement).getContext('webgl2')!;
    const ext = gl.getExtension('WEBGL_lose_context')!;
    const counts = { buffers: 0, bufferData: 0, bufferSubData: 0, bytes: 0, textures: 0, timelineMutations: 0 };
    Object.assign(window, { counts, loseTestContext: () => ext.loseContext(), restoreTestContext: () => ext.restoreContext() });
    gl.bufferData = new Proxy(gl.bufferData, { apply(target, receiver, args) {
      counts.buffers++;
      counts.bufferData++;
      counts.bytes += args[1]?.byteLength ?? 0;
      return Reflect.apply(target, receiver, args);
    }});
    gl.bufferSubData = new Proxy(gl.bufferSubData, { apply(target, receiver, args) {
      counts.buffers++;
      counts.bufferSubData++;
      counts.bytes += args[2]?.byteLength ?? 0;
      return Reflect.apply(target, receiver, args);
    }});
    gl.texImage2D = new Proxy(gl.texImage2D, { apply(target, receiver, args) {
      counts.textures++;
      return Reflect.apply(target, receiver, args);
    }});
    new MutationObserver(m => counts.timelineMutations += m.length)
      .observe(document.querySelector('[data-testid="diffusion-timeline-dock"]')!,
        { subtree: true, childList: true, attributes: true });
  });
  for (let i = 0; i < 10; i++) await set(i * 10);
  const readCounts = () => page.evaluate(() => ({ ...(window as unknown as Window & { counts: Record<string, number> }).counts }));
  const counts = await readCounts();
  console.log('10 reveal inputs', counts);
  // Reveal-only inputs update ONLY revealVbo via bufferSubData (10 uploads, 1,760 B, 0 bufferData, 0 textures, 0 timeline mutations)
  expect(counts.buffers).toBe(10);
  expect(counts.bufferSubData).toBe(10);
  expect(counts.bufferData).toBe(0);
  expect(counts.bytes).toBe(1760);
  expect(counts.textures).toBe(0);
  expect(counts.timelineMutations).toBe(0);

  // Verify a true layer change still uploads full geometry + fresh layer atlas
  await id('layer-select').selectOption('1');
  await waitForDiffusionSettled(page);
  const afterLayer = await readCounts();
  expect(afterLayer.bufferData).toBeGreaterThan(3);
  expect(afterLayer.textures).toBeGreaterThanOrEqual(1);

  // Verify reveal drag still uses reveal-only path, then context-loss restore performs a full upload with pixel parity
  await set(50);
  const afterReveal = await readCounts();
  expect(afterReveal.bufferSubData).toBe(afterLayer.bufferSubData + 1);
  expect(afterReveal.bufferData).toBe(afterLayer.bufferData);
  const beforeLoss = await id('canvas').screenshot();
  await page.evaluate(() => (window as unknown as Window & { loseTestContext(): void }).loseTestContext());
  const notice = page.locator('.df-webgl-fallback');
  await expect(notice).toBeVisible();
  await page.evaluate(() => (window as unknown as Window & { restoreTestContext(): void }).restoreTestContext());
  await expect(notice).toBeHidden();
  await waitForDiffusionSettled(page);
  const afterRestore = await readCounts();
  expect(afterRestore.bufferData).toBeGreaterThan(afterReveal.bufferData + 3);
  expect(afterRestore.textures).toBeGreaterThan(afterReveal.textures);
  expect((await id('canvas').screenshot()).equals(beforeLoss)).toBe(true);
  expect((await getDiffusionDebug(page)).glErrorCount).toBe(0);
  guards.assertClean();
});

test('Bidir header clears numeric cells; architecture separates VLM EOS and theoretical KV', async ({ page }) => {
  const guards = attachRuntimeGuards(page);
  await page.goto(ROOT_BASE_URL + '/diffusion/');
  await waitForDiffusionSettled(page);
  const id = (s: string) => page.getByTestId('diffusion-' + s);
  await id('view-mask_explorer').click();
  await id('mask-tab-block_bidir').click();
  await waitForDiffusionSettled(page);
  const header = page.locator('.df-ov-axis-header:visible').filter({ hasText: /^Q=4$/ });
  await expect(header).toBeInViewport({ ratio: .98 });
  const collisions = await header.evaluate(h => {
    const r = h.getBoundingClientRect();
    const nums = Array.from(document.querySelectorAll('.df-ov-cell-num'))
      .map(n => n.getBoundingClientRect()).filter(n => n.width > 0);
    return { count: nums.length, overlaps: nums.filter(n =>
      r.left < n.right && n.left < r.right && r.top < n.bottom && n.top < r.bottom).length };
  });
  expect(collisions.count).toBeGreaterThan(0);
  expect(collisions.overlaps).toBe(0);
  await id('inspector-toggle').click();
  await id('inspector-tab-architecture').click();
  const drawer = id('inspector-drawer');
  await expect(drawer).toContainText('cfg=11 · gen=[11,2] · tok=11');
  await expect(drawer).toContainText('80.00 GiB');
  await expect(drawer).toContainText('160.00 GiB');
  await expect(drawer).toContainText('theoretical KV');
  expect((await getDiffusionDebug(page)).glErrorCount).toBe(0);
  guards.assertClean();
});

test('Guided Tour construction is deferred until first intentional entry (#63)', async ({ page }) => {
  const guards = attachRuntimeGuards(page);
  await page.goto(ROOT_BASE_URL + '/diffusion/', { waitUntil: 'networkidle' });
  await waitForDiffusionSettled(page);

  const before = await getDiffusionDebug(page);
  expect(before.tourActive).toBe(false);
  expect(before.tourInitialized).toBe(false);
  expect(before.tourTotalBeats).toBe(26);

  // Free-explore navigation must not eagerly initialize the shadow tour session
  await page.getByTestId('diffusion-step-btn').click();
  await page.getByTestId('diffusion-view-gqa_rope').click();
  await waitForDiffusionSettled(page);
  const preTour = await getDiffusionDebug(page);
  expect(preTour.tourInitialized).toBe(false);

  // First intentional tour entry lazily builds all 26 beats and restores free-explore on exit
  await page.getByTestId('diffusion-tour-toggle').click();
  await waitForDiffusionSettled(page);
  const inTour = await getDiffusionDebug(page);
  expect(inTour.tourActive).toBe(true);
  expect(inTour.tourInitialized).toBe(true);
  expect(inTour.tourBeatIndex).toBe(0);
  expect(inTour.tourTotalBeats).toBe(26);

  await page.getByTestId('diffusion-tour-act-4').click();
  await waitForDiffusionSettled(page);
  expect((await getDiffusionDebug(page)).tourBeatIndex).toBeGreaterThan(15);

  await page.getByTestId('diffusion-tour-exit').click();
  await waitForDiffusionSettled(page);
  const restored = await getDiffusionDebug(page);
  expect(restored.tourActive).toBe(false);
  expect(restored.tourInitialized).toBe(true);
  expect(restored.viewMode).toBe(preTour.viewMode);
  expect(restored.activeRecordId).toBe(preTour.activeRecordId);
  expect(restored.glErrorCount).toBe(0);
  guards.assertClean();
});

test('Operation steppers visibly update scenes/formulas and preserve keyboard focus (#47)', async ({ page }) => {
  const guards = attachRuntimeGuards(page);
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto(ROOT_BASE_URL + '/diffusion/', { waitUntil: 'networkidle' });
  await waitForDiffusionSettled(page);
  const id = (s: string) => page.getByTestId('diffusion-' + s);

  // Mask Explorer hides redundant stepper bar (uses real 5-tab mask switcher)
  await id('view-mask_explorer').click();
  await waitForDiffusionSettled(page);
  await expect(id('stepper-bar').locator('button:visible')).toHaveCount(0);

  // Embedding, Output Head, and Spec & KV steppers must visibly change scene, formula, and subtitle,
  // and keep focus on the activated button when triggered with Enter
  await id('mode-linear_spec_lora').click();
  await id('step-btn').click();
  await waitForDiffusionSettled(page);

  for (const view of ['embedding', 'output', 'spec_verify'] as const) {
    await id(`view-${view}`).click();
    await waitForDiffusionSettled(page);
    const btns = id('stepper-bar').locator('button:visible');
    const count = await btns.count();
    expect(count, `${view} stepper button count`).toBeGreaterThanOrEqual(3);

    const s0 = await id('canvas').screenshot();
    const f0 = await id('formula-dock').textContent();
    const t0 = await page.locator('.df-view-caption').textContent();

    await btns.last().focus();
    await page.keyboard.press('Enter');
    await waitForDiffusionSettled(page);

    const focusedInBar = await page.evaluate(() => {
      const ae = document.activeElement;
      return Boolean(ae && ae.tagName === 'BUTTON' && ae.closest('[data-testid="diffusion-stepper-bar"]'));
    });
    expect(focusedInBar, `${view} Enter must preserve button focus inside stepper bar`).toBe(true);

    const s1 = await id('canvas').screenshot();
    const f1 = await id('formula-dock').textContent();
    const t1 = await page.locator('.df-view-caption').textContent();
    expect(s1.equals(s0), `${view} canvas must change between first and last step`).toBe(false);
    expect(f1, `${view} formula must change between first and last step`).not.toBe(f0);
    expect(t1, `${view} caption must change between first and last step`).not.toBe(t0);
  }

  expect((await getDiffusionDebug(page)).glErrorCount).toBe(0);
  guards.assertClean();
});

for (const [width, height] of [[667, 375], [320, 568]] as const) {
  test(`Short phone ${width}x${height}: timeline, formula dock, GQA planes & scrubber are hit-testable and keyboard-reachable (#45)`, async ({ browser }) => {
    const context = await browser.newContext({ viewport: { width, height }, isMobile: true, hasTouch: true });
    const page = await context.newPage();
    const guards = attachRuntimeGuards(page);
    try {
      await page.emulateMedia({ reducedMotion: 'reduce' });
      await page.goto(ROOT_BASE_URL + '/diffusion/', { waitUntil: 'networkidle' });
      await waitForDiffusionSettled(page);

      const assertHitTestable = async (selector: string, label: string) => {
        const loc = page.locator(selector).first();
        await loc.scrollIntoViewIfNeeded();
        await waitFrames(page, 2);
        const res = await loc.evaluate((el) => {
          const b = el.getBoundingClientRect();
          const cx = b.left + b.width / 2;
          const cy = b.top + b.height / 2;
          const top = document.elementFromPoint(cx, cy);
          return {
            w: b.width,
            h: b.height,
            inVp: b.top >= -1 && b.bottom <= window.innerHeight + 1 && b.left >= -1 && b.right <= window.innerWidth + 1,
            hitSelf: Boolean(top && (el === top || el.contains(top) || top.contains(el))),
          };
        });
        expect(res.w, `${label} width`).toBeGreaterThan(0);
        expect(res.h, `${label} height`).toBeGreaterThan(0);
        expect(res.inVp, `${label} in viewport at ${width}x${height}`).toBe(true);
        expect(res.hitSelf, `${label} hit-testable via elementFromPoint at ${width}x${height}`).toBe(true);
      };

      const overflowMacro = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      expect(overflowMacro, `Macro horizontal overflow at ${width}x${height}`).toBeLessThanOrEqual(1);
      const macroStage = (await page.locator('.df-stage').boundingBox())!;
      expect(macroStage.height, `Macro stage height at ${width}x${height}`).toBeGreaterThanOrEqual(140);
      await assertHitTestable('[data-testid="diffusion-timeline-dock"] .df-timeline-node', 'Macro timeline node');
      await assertHitTestable('[data-testid="diffusion-formula-dock"]', 'Macro formula dock');

      // Switch to GQA and open RoPE Phasor
      await page.getByTestId('diffusion-view-gqa_rope').scrollIntoViewIfNeeded();
      await page.getByTestId('diffusion-view-gqa_rope').click();
      await waitForDiffusionSettled(page);
      const toggle = page.getByTestId('diffusion-rope-phasor-toggle');
      if ((await toggle.getAttribute('aria-expanded')) !== 'true') {
        await toggle.scrollIntoViewIfNeeded();
        await toggle.click();
        await waitFrames(page, 2);
      }

      const overflowGqa = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      expect(overflowGqa, `GQA horizontal overflow at ${width}x${height}`).toBeLessThanOrEqual(1);
      const gqaStage = (await page.locator('.df-stage').boundingBox())!;
      expect(gqaStage.height, `GQA stage height at ${width}x${height}`).toBeGreaterThanOrEqual(140);

      // Verify GQA plane buttons, scrubber, timeline, and formula dock are hit-testable & interactive
      await assertHitTestable('[data-testid="diffusion-rope-plane-2"]', 'GQA plane-2 button');
      await page.getByTestId('diffusion-rope-plane-2').focus();
      await page.keyboard.press('Enter');
      await expect(page.getByTestId('diffusion-rope-plane-2')).toHaveAttribute('aria-pressed', 'true');

      await assertHitTestable('[data-testid="diffusion-rope-pos-scrubber"]', 'GQA RoPE scrubber');
      const scrubber = page.getByTestId('diffusion-rope-pos-scrubber');
      await scrubber.focus();
      await scrubber.press('End');
      await expect(scrubber).toHaveValue('31');

      await assertHitTestable('[data-testid="diffusion-timeline-dock"] .df-timeline-node', 'GQA timeline node');
      await assertHitTestable('[data-testid="diffusion-formula-dock"]', 'GQA formula dock');

      expect((await getDiffusionDebug(page)).glErrorCount).toBe(0);
      guards.assertClean();
    } finally {
      await context.close();
    }
  });
}
